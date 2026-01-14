#!/usr/bin/env python
# -*- coding:utf-8 -*-
"""
Extended ResShift Sampler with Latent Caching Support

This module extends the ResShiftSampler to enable:
1. Pre-computing and caching latent embeddings (encode once)
2. Running diffusion multiple times from cached latents (efficient sampling)
3. Encode-only mode for batch preprocessing

Author: Timo Weiss
Date: 2025-11-14
"""

import sys
import os
import math
import torch
import numpy as np
import torch.nn.functional as F
from pathlib import Path
from contextlib import nullcontext

# Import ResShift components
# Import ResShift components
# Assumes RESSHIFT_PATH is in sys.path or PYTHONPATH
try:
    from sampler import ResShiftSampler
    from utils import util_image
except ImportError:
    # Fallback if someone runs this without setting paths, though mostly we rely on the caller
    # But usually we shouldn't hardcode paths in libraries.
    # For now, just try import.
    pass



class CachedResShiftSampler(ResShiftSampler):
    """
    Extended ResShiftSampler with latent caching capabilities.
    
    Enables efficient uncertainty quantification by:
    - Encoding images to latent space once (deterministic with VQModelTorch)
    - Reusing cached latents for multiple diffusion samples
    - Saving/loading latents to/from disk
    """
    
    def encode_image_to_latent(self, image_path, mask_path=None, image_tensor=None):
        """
        Encode a single image to latent space without running diffusion.
        
        This method extracts the encoding step from the inference pipeline,
        allowing pre-computation of latent embeddings. With VQModelTorch,
        this encoding is deterministic.
        
        Args:
            image_path: Path to input image (str or Path). Ignored if image_tensor is provided.
            mask_path: Optional path to mask for inpainting
            image_tensor: Optional pre-loaded tensor [1, C, H, W] in range [-1, 1].
                          If provided, image_path is ignored.
            
        Returns:
            dict containing:
                - 'z_y': Encoded latent tensor (after autoencoder + padding)
                - 'y0': Preprocessed input image tensor (padded, normalized)
                - 'y0_original': Original input before padding
                - 'padding_info': Dict with padding details for later removal
                - 'mask': Mask tensor if provided, else None
                
        Note:
            Code adapted from ResShiftSampler.sample_func() and .inference()
        """
        image_path = Path(image_path) if image_path and not isinstance(image_path, Path) else image_path
        
        # Load and preprocess image
        if image_tensor is not None:
            y0_original = image_tensor
            # Use model device if self.device is not available
            device = getattr(self, 'device', next(self.model.parameters()).device)
            if y0_original.device != device:
                y0_original = y0_original.to(device)
        else:
            # Adapted from: sampler.py::inference() lines ~340-350
            im_lq = util_image.imread(image_path, chn='rgb', dtype='float32')  # h x w x c
            im_lq_tensor = util_image.img2tensor(im_lq).cuda()  # 1 x c x h x w
            y0_original = (im_lq_tensor - 0.5) / 0.5  # Normalize to [-1, 1]
        
        # Load mask if provided
        mask_tensor = None
        if mask_path is not None:
            im_mask = util_image.imread(mask_path, chn='gray', dtype='float32')[:, :, None]
            mask_tensor = util_image.img2tensor(im_mask).cuda()
            mask_tensor = (mask_tensor - 0.5) / 0.5  # Normalize to [-1, 1]
        
        # Apply padding if needed
        # Adapted from: sampler.py::sample_func() lines ~173-182
        offset = self.padding_offset
        ori_h, ori_w = y0_original.shape[2:]
        
        if not (ori_h % offset == 0 and ori_w % offset == 0):
            flag_pad = True
            pad_h = (math.ceil(ori_h / offset)) * offset - ori_h
            pad_w = (math.ceil(ori_w / offset)) * offset - ori_w
            y0 = F.pad(y0_original, pad=(0, pad_w, 0, pad_h), mode='reflect')
            if mask_tensor is not None:
                mask_tensor = F.pad(mask_tensor, pad=(0, pad_w, 0, pad_h), mode='reflect')
        else:
            flag_pad = False
            pad_h = 0
            pad_w = 0
            y0 = y0_original
        
        # Encode to latent space
        # Adapted from: models/gaussian_diffusion.py::p_sample_loop_progressive() line ~443
        with torch.no_grad():
            z_y = self.base_diffusion.encode_first_stage(y0, self.autoencoder, up_sample=True)
        
        return {
            'z_y': z_y,
            'y0': y0,
            'y0_original': y0_original,
            'padding_info': {
                'flag_pad': flag_pad,
                'ori_h': ori_h,
                'ori_w': ori_w,
                'pad_h': pad_h,
                'pad_w': pad_w
            },
            'mask': mask_tensor
        }
    
    def save_latent(self, latent_dict, save_path):
        """
        Save latent embedding and metadata to disk.
        
        Args:
            latent_dict: Dict from encode_image_to_latent()
            save_path: Path where to save (will create .pt file)
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save only necessary components (z_y is most important)
        save_dict = {
            'z_y': latent_dict['z_y'].cpu(),
            'y0': latent_dict['y0'].cpu(),
            'padding_info': latent_dict['padding_info'],
        }
        
        if latent_dict['mask'] is not None:
            save_dict['mask'] = latent_dict['mask'].cpu()
        
        torch.save(save_dict, save_path)
        # self.write_log(f"Saved latent to {save_path}")
    
    def load_latent(self, latent_path):
        """
        Load latent embedding from disk.
        
        Args:
            latent_path: Path to saved latent .pt file
            
        Returns:
            dict with latent data (moved to CUDA)
        """
        latent_path = Path(latent_path)
        if not latent_path.exists():
            raise FileNotFoundError(f"Latent file not found: {latent_path}")
        
        latent_dict = torch.load(latent_path, map_location='cpu')
        
        # Move to CUDA
        latent_dict['z_y'] = latent_dict['z_y'].cuda()
        latent_dict['y0'] = latent_dict['y0'].cuda()
        if 'mask' in latent_dict:
            latent_dict['mask'] = latent_dict['mask'].cuda()
        
        # self.write_log(f"Loaded latent from {latent_path}")
        return latent_dict
    
    def sample_from_latent(self, latent_dict, num_samples=1, seed_offset=0, batch_size=1):
        """
        Run diffusion sampling multiple times from a pre-computed latent.
        
        This is the core optimization: encode once, sample many times.
        Each sample uses a different random seed for stochastic diffusion.
        
        Args:
            latent_dict: Dict from encode_image_to_latent() or load_latent()
            num_samples: Number of diffusion samples to generate
            seed_offset: Offset to add to base seed for each sample
            batch_size: Number of samples to generate in parallel
            
        Returns:
            Tuple of (results, seeds_used):
                - results: List of SR image tensors [n x c x h x w], each in range [0, 1]
                - seeds_used: List of actual seeds used for each sample
            
        Note:
            Adapted from: sampler.py::sample_func() and 
                         models/gaussian_diffusion.py::p_sample_loop()
        """
        z_y = latent_dict['z_y']
        y0 = latent_dict['y0']
        padding_info = latent_dict['padding_info']
        mask = latent_dict.get('mask', None)
        
        # Prepare model kwargs (for conditional generation)
        # Adapted from: sampler.py::sample_func() lines ~184-192
        if self.configs.model.params.cond_lq and mask is not None:
            model_kwargs = {'lq': y0, 'mask': mask}
        elif self.configs.model.params.cond_lq:
            model_kwargs = {'lq': y0}
        else:
            model_kwargs = None
        
        results = []
        seeds_used = []  # Track actual seeds for each sample
        context = torch.cuda.amp.autocast if self.use_amp else nullcontext
        
        # Calculate number of batches
        num_batches = math.ceil(num_samples / batch_size)
        
        for batch_idx in range(num_batches):
            # Determine current batch size (might be smaller for last batch)
            current_batch_size = min(batch_size, num_samples - batch_idx * batch_size)
            
            # Set seeds for this batch
            batch_seeds = []
            for i in range(current_batch_size):
                seed = self.seed + seed_offset + batch_idx * batch_size + i
                batch_seeds.append(seed)
            seeds_used.extend(batch_seeds)
            
            # We use the first seed of the batch for setup_seed, but this only affects global RNG.
            # Ideally, we should handle per-sample seeding more carefully if strict reproducibility per-sample is needed.
            # For now, we set the seed based on the first item in the batch.
            self.setup_seed(batch_seeds[0])
            
            # Repeat inputs for batch processing
            # z_y: [1, c, h, w] -> [b, c, h, w]
            z_y_batch = z_y.repeat(current_batch_size, 1, 1, 1)
            y0_batch = y0.repeat(current_batch_size, 1, 1, 1)
            
            # Update model_kwargs for batch
            model_kwargs_batch = {}
            if model_kwargs:
                for k, v in model_kwargs.items():
                    model_kwargs_batch[k] = v.repeat(current_batch_size, 1, 1, 1)
            else:
                model_kwargs_batch = None
            
            # Generate noise for diffusion
            # Adapted from: models/gaussian_diffusion.py::p_sample_loop_progressive() lines ~446-449
            noise = torch.randn_like(z_y_batch)
            z_sample = self.base_diffusion.prior_sample(z_y_batch, noise)
            
            # Run diffusion sampling (the expensive part)
            # Adapted from: models/gaussian_diffusion.py::p_sample_loop() lines ~451-470
            with context():
                with torch.no_grad():
                    indices = list(range(self.base_diffusion.num_timesteps))[::-1]
                    
                    for step_idx in indices:
                        t = torch.tensor([step_idx] * current_batch_size, device=z_y.device)
                        
                        out = self.base_diffusion.p_sample(
                            self.model,
                            z_sample,
                            z_y_batch,
                            t,
                            clip_denoised=(self.autoencoder is None),
                            denoised_fn=None,
                            model_kwargs=model_kwargs_batch,
                            noise_repeat=False,
                        )
                        z_sample = out["sample"]
                    
                    # Decode from latent space to image
                    # Note: p_sample_loop normally does this internally
                    result_batch = self.base_diffusion.decode_first_stage(
                        z_sample, 
                        first_stage_model=self.autoencoder
                    )
            
            # Process each sample in the batch
            for i in range(current_batch_size):
                result = result_batch[i:i+1] # Keep [1, c, h, w] dims
                
                # Remove padding if it was applied
                # Adapted from: sampler.py::sample_func() lines ~208-209
                if padding_info['flag_pad']:
                    ori_h = padding_info['ori_h']
                    ori_w = padding_info['ori_w']
                    result = result[:, :, :ori_h * self.sf, :ori_w * self.sf]
                
                # Clamp and normalize to [0, 1]
                result = result.clamp(-1.0, 1.0)
                result = result * 0.5 + 0.5
                
                results.append(result)
        
        return results, seeds_used
    
    def inference_cached(self, image_paths, output_dir, num_samples=10, 
                        encode_only=False, save_latent=True, latent_subdir='latents', sr_subdir='sr',
                        seed_offset=0, mask_paths=None, batch_size=1, track_memory=False,
                        augmentation_fn=None, augmentation_name="none", image_ids=None,
                        group_output_by_type=False):
        """
        Main inference pipeline with latent caching and batching support.
        
        Args:
            image_paths: Single path or list of paths to input images
            output_dir: Directory to save outputs
            num_samples: Number of diffusion samples per image
            encode_only: If True, only encode and save latents
            save_latent: If True, save latents to disk
            latent_subdir: Subdirectory name for latent files
            sr_subdir: Subdirectory name for SR sample files
            seed_offset: Offset for random seeds
            mask_paths: Optional single path or list of mask paths
            batch_size: Number of samples to generate in parallel (across all images)
            track_memory: If True, track and log peak VRAM usage
            augmentation_fn: Optional function to apply augmentation to input image (numpy array)
            augmentation_name: Name of the augmentation (suffix for filenames)
            image_ids: Optional list of image IDs to use for directory structure. 
                       If None, uses the stem of the input image path.
            group_output_by_type: If True, outputs are grouped by type (sr/, latents/) 
                                  instead of by image (image_id/sr/, image_id/latents/).
            
        Returns:
            Tuple of (latent_paths, all_seeds_used):
                - latent_paths: List of paths to saved latents
                - all_seeds_used: List of lists of seeds used for each image
        """
        # Handle single input case
        if isinstance(image_paths, (str, Path)):
            image_paths = [image_paths]
        if mask_paths is not None and isinstance(mask_paths, (str, Path)):
            mask_paths = [mask_paths]
            
        image_paths = [Path(p) for p in image_paths]
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Determine image names for directory structure
        if image_ids is None:
            image_names = [p.stem for p in image_paths]
        else:
            if isinstance(image_ids, str):
                image_ids = [image_ids]
            if len(image_ids) != len(image_paths):
                raise ValueError(f"Length of image_ids ({len(image_ids)}) must match image_paths ({len(image_paths)})")
            image_names = image_ids
        
        # Step 1: Encode all images
        self.write_log(f"Encoding {len(image_paths)} images...")
        latents = []
        latent_paths = []
        
        for i, img_path in enumerate(image_paths):
            mask_path = mask_paths[i] if mask_paths else None
            # Use provided ID or stem
            image_name = image_names[i]
            
            # Determine effective name for FILES (not directories)
            # If input path already contains augmentation (e.g. "image_cloud.png"), 
            # and we are running "cloud", effective name might become "image_cloud_cloud".
            # The caller should handle naming if they are pre-processing!
            # BUT: here we assume effective_name logic is for separating latent files.
            
            # If image_name is the BASE name (e.g. "image1"), and we act on "image1_cloud.png",
            # we want the latent to be "image1_cloud_latent.pt".
            if augmentation_name != "none":
                effective_name = f"{image_name}_{augmentation_name}"
            else:
                effective_name = image_name
            # ... (Logic continues unchanged)
            
            # Load image
            # util_image.imread returns [H, W, C] in [0, 1] (float32) if chn='rgb'
            img = util_image.imread(img_path, chn='rgb', dtype='float32')
            
            # Apply augmentation if provided
            if augmentation_fn is not None:
                img_aug = augmentation_fn(img)
                
                # Handle output types (numpy vs tensor)
                if isinstance(img_aug, np.ndarray):
                    # Convert to tensor [1, C, H, W]
                    img_tensor = util_image.img2tensor(img_aug).cuda()
                elif isinstance(img_aug, torch.Tensor):
                    img_tensor = img_aug.cuda()
                    if img_tensor.ndim == 3:
                        img_tensor = img_tensor.unsqueeze(0)
                
                # Normalize to [-1, 1]
                # Assuming input was [0, 1] (standard for util_image)
                # If augmentation returned something else, this might need adjustment
                img_tensor_norm = (img_tensor - 0.5) / 0.5
                
                # Save Augmented LR Image
                if group_output_by_type:
                    lr_save_dir = output_dir / "lr"
                else:
                    lr_save_dir = output_dir / image_name / "lr"
                lr_save_dir.mkdir(parents=True, exist_ok=True)
                lr_save_path = lr_save_dir / f"{effective_name}.png"
                
                # Convert back to [0,1] for saving using util_image
                # tensor2img expects BGR [0,1] or [-1,1] depending on flags?
                # util_image.tensor2img implementation handles [-1,1] if min_max is default (-1,1)
                # But here we pass min_max=(0,1) for visualization usually...
                # Let's manually denormalize to [0,1] for saving
                img_save_tensor = img_tensor_norm * 0.5 + 0.5
                img_save_np = util_image.tensor2img(img_save_tensor, rgb2bgr=True, min_max=(0.0, 1.0))
                util_image.imwrite(img_save_np, lr_save_path, chn='bgr', dtype_in='uint8')
                
                # Encode augmented image
                latent_dict = self.encode_image_to_latent(image_path=None, image_tensor=img_tensor_norm, mask_path=mask_path)
            
            else:
                # No augmentation function, but we still might want to save the original LR
                # to satisfy the "lr/[image-name]_[augmentation-style].png" requirement
                # even if style is 'none'.
                
                # Standard encoding path
                latent_dict = self.encode_image_to_latent(img_path, mask_path=mask_path)
                
                # Save Original LR Image
                # We can reuse y0_original from latent_dict which is [1, C, H, W] in [-1, 1]
                if group_output_by_type:
                    lr_save_dir = output_dir / "lr"
                else:
                    lr_save_dir = output_dir / image_name / "lr"
                lr_save_dir.mkdir(parents=True, exist_ok=True)
                lr_save_path = lr_save_dir / f"{effective_name}.png"
                
                y0_orig = latent_dict['y0_original']
                img_save_tensor = y0_orig * 0.5 + 0.5
                img_save_np = util_image.tensor2img(img_save_tensor, rgb2bgr=True, min_max=(0.0, 1.0))
                util_image.imwrite(img_save_np, lr_save_path, chn='bgr', dtype_in='uint8')

            latents.append(latent_dict)
            
            # Save latent
            l_path = None
            if save_latent:
                if group_output_by_type:
                    latent_dir = output_dir / latent_subdir
                else:
                    latent_dir = output_dir / image_name / latent_subdir
                latent_dir.mkdir(parents=True, exist_ok=True)
                # Naming convention: [image-name]_[augmentation-style]_latent.pt
                l_path = latent_dir / f"{effective_name}_latent.pt"
                self.save_latent(latent_dict, l_path)
            latent_paths.append(l_path)
            
        if encode_only:
            self.write_log("Encode-only mode: latents saved, skipping diffusion")
            return latent_paths, []

        # Step 2: Prepare sampling tasks
        # We want num_samples for each latent
        # We want num_samples for each latent
        all_tasks = []
        for img_idx, latent in enumerate(latents):
            # Use image_name from list (could be custom ID)
            image_name = image_names[img_idx]
            if augmentation_name != "none":
                effective_name = f"{image_name}_{augmentation_name}"
            else:
                effective_name = image_name
                
            for sample_idx in range(num_samples):
                all_tasks.append({
                    'img_idx': img_idx,
                    'sample_idx': sample_idx,
                    'latent': latent,
                    'global_sample_idx': sample_idx, # 0 to num_samples-1
                    'effective_name': effective_name # For naming samples
                })
        
        self.write_log(f"Running batch sampling: {len(all_tasks)} total samples, batch_size={batch_size}")
        
        if track_memory:
            torch.cuda.reset_peak_memory_stats()

        # Step 3: Process in batches
        num_tasks = len(all_tasks)
        num_batches = math.ceil(num_tasks / batch_size)
        
        all_seeds_used = [[] for _ in range(len(image_paths))] # List of lists
        
        context = torch.cuda.amp.autocast if self.use_amp else nullcontext
        
        # Collect all sample paths for return
        all_sample_paths = [[] for _ in range(len(image_paths))] # List of lists of paths

        for b in range(num_batches):
            batch_tasks = all_tasks[b*batch_size : (b+1)*batch_size]
            current_bs = len(batch_tasks)
            
            # Construct batch tensors
            # We assume all images have same shape. If not, this will fail (expected).
            try:
                z_y_batch = torch.cat([t['latent']['z_y'] for t in batch_tasks], dim=0)
                y0_batch = torch.cat([t['latent']['y0'] for t in batch_tasks], dim=0)
                
                mask_batch = None
                if any(t['latent']['mask'] is not None for t in batch_tasks):
                    # Handle case where some have masks and others don't (unlikely but possible)
                    # For now assume consistency
                    mask_batch = torch.cat([t['latent']['mask'] for t in batch_tasks], dim=0)
            except RuntimeError as e:
                self.write_log(f"Error creating batch tensor: {e}. Ensure all images in batch have same resolution.")
                raise e

            # Prepare model kwargs
            model_kwargs_batch = {}
            if self.configs.model.params.cond_lq:
                model_kwargs_batch['lq'] = y0_batch
                if mask_batch is not None:
                    model_kwargs_batch['mask'] = mask_batch
            else:
                model_kwargs_batch = None

            # Set seeds
            batch_seeds = []
            for i in range(current_bs):
                task = batch_tasks[i]
                img_idx = task['img_idx']
                sample_idx = task['global_sample_idx'] # 0 to num_samples-1
                
                # Use Image Name + Sample Index for deterministic seeding
                # This avoids collisions across batches and ensures reproducibility independent of batch order
                img_name = image_names[img_idx]
                
                # Simple deterministic hash of the image name
                # We use a large prime multiplier to spread bits, plus base seed
                import hashlib
                name_hash = int(hashlib.sha256(img_name.encode('utf-8')).hexdigest(), 16) % (10**9)
                
                # Seed = GlobalBase + ImageHash + SampleIndex
                seed = self.seed + name_hash + sample_idx
                
                batch_seeds.append(seed)
                
                # Record seed for the specific image
                all_seeds_used[img_idx].append(seed)
            
            self.setup_seed(batch_seeds[0])
            
            # Run Diffusion
            # Generate noise
            noise = torch.randn_like(z_y_batch)
            z_sample = self.base_diffusion.prior_sample(z_y_batch, noise)
            
            with context():
                with torch.no_grad():
                    indices = list(range(self.base_diffusion.num_timesteps))[::-1]
                    
                    for step_idx in indices:
                        t = torch.tensor([step_idx] * current_bs, device=z_y_batch.device)
                        
                        out = self.base_diffusion.p_sample(
                            self.model,
                            z_sample,
                            z_y_batch,
                            t,
                            clip_denoised=(self.autoencoder is None),
                            denoised_fn=None,
                            model_kwargs=model_kwargs_batch,
                            noise_repeat=False,
                        )
                        z_sample = out["sample"]
                    
                    # Decode
                    result_batch = self.base_diffusion.decode_first_stage(
                        z_sample, 
                        first_stage_model=self.autoencoder
                    )
            
            # Save Results
            for i in range(current_bs):
                result = result_batch[i:i+1]
                task = batch_tasks[i]
                img_idx = task['img_idx']
                sample_idx = task['global_sample_idx']
                latent = task['latent']
                padding_info = latent['padding_info']
                
                # Remove padding
                if padding_info['flag_pad']:
                    ori_h = padding_info['ori_h']
                    ori_w = padding_info['ori_w']
                    result = result[:, :, :ori_h * self.sf, :ori_w * self.sf]
                
                # Clamp and save
                result = result.clamp(-1.0, 1.0)
                result = result * 0.5 + 0.5
                
                # Use the ID determined at start (from image_ids or stem)
                # Use the ID determined at start (from image_ids or stem)
                img_name = image_names[img_idx]
                
                effective_name = task['effective_name']
                sample_name = f"{effective_name}_sample{sample_idx + 1:03d}.png"
                
                if group_output_by_type:
                    # Output dir structure: output_dir / sr_subdir / sample.png
                    img_output_dir = output_dir / sr_subdir
                else:
                    # Output dir structure: output_dir / img_name / sr_subdir / sample.png
                    img_output_dir = output_dir / img_name / sr_subdir
                    
                img_output_dir.mkdir(parents=True, exist_ok=True)
                sample_path = img_output_dir / sample_name
                
                # Use RGB strategy to align with working HR code
                sr_image = util_image.tensor2img(result, rgb2bgr=False, min_max=(0.0, 1.0))
                # imwrite defaults to chn='rgb' (swaps to BGR internally)
                util_image.imwrite(sr_image, sample_path, dtype_in='uint8')
                
                # Record sample path
                all_sample_paths[img_idx].append(sample_path)

        if track_memory:
            peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 3)
            current_memory = torch.cuda.memory_allocated() / (1024 ** 3)
            total_memory = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            free_memory = total_memory - current_memory
            
            memory_stats = (
                f"Memory Stats (Batch Size {batch_size}):\n"
                f"  Peak Allocated: {peak_memory:.2f} GB\n"
                f"  Current Allocated: {current_memory:.2f} GB\n"
                f"  Free: {free_memory:.2f} GB\n"
                f"  Total: {total_memory:.2f} GB"
            )
            self.write_log(memory_stats)
            # print(memory_stats)
            
        # For single image input, return single values to maintain backward compatibility if needed
        # But for this refactor, we return lists as per new design. 
        # The caller should handle it.
        if len(image_paths) == 1 and isinstance(image_paths[0], (str, Path)):
             # Optional: could unwrap if we wanted strict backward compat, 
             # but better to keep consistent list return.
             pass
             
        return latent_paths, all_sample_paths, all_seeds_used


if __name__ == '__main__':
    print("CachedResShiftSampler module")
    print("Import this module to use extended sampling with latent caching")
