import sys
import os
import time
from pathlib import Path
import glob
from omegaconf import OmegaConf
import torch
import numpy as np
import matplotlib.pyplot as plt
import shutil
import argparse
import ast

# Import modules (assuming PYTHONPATH is set correctly)
# We will setup imports in main() after path setup if needed, 
# but usually it's better to import at top level if PYTHONPATH is externally set.
# The SLURM script sets PYTHONPATH.
from modules.cached_sampler import CachedResShiftSampler
from modules.results_tracker import ResultsTracker
from modules.metrics import Metrics
from modules.augmentations import AUGMENTATIONS
from modules.forward_model import downsample_image
from utils import util_image

# ============ ARGUMENT PARSING ============
def parse_args():
    parser = argparse.ArgumentParser(description="Cached ResShift Inference")
    
    # Model & Config Paths
    parser.add_argument("--resshift_path", type=str, required=True, help="Path to ResShift code root")
    parser.add_argument("--model_path", type=str, required=True, help="Path to diffusion model weights")
    parser.add_argument("--vqgan_path", type=str, required=True, help="Path to VQGAN/Autoencoder weights")
    parser.add_argument("--config_path", type=str, required=True, help="Path to model config file")
    
    # Input/Output
    parser.add_argument("--input_dir", type=str, default=None, help="Directory with input LR images (optional if HR is provided)")
    parser.add_argument("--hr_dir", type=str, default=None, help="Directory with input HR images (preferred)")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    
    # Inference Settings
    parser.add_argument("--num_samples", type=int, default=10, help="Number of samples per image")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for sampling")
    parser.add_argument("--scale_factor", type=int, default=4, help="Scale factor")
    parser.add_argument("--chop_size", type=int, default=512, help="Chop size")
    parser.add_argument("--seed", type=int, default=12345, help="Random seed")
    
    # Selection
    parser.add_argument("--max_images", type=int, default=None, help="Limit number of images")
    parser.add_argument("--selection_mode", type=str, default='random', choices=['random', 'slice'], help="Selection mode")
    
    # Augmentation
    parser.add_argument('--augmentation', type=str, nargs='+', default=['none'],
                        help='Specific augmentations to apply. Options: none, channel_rotation, cloud_overlay. Default: none')
    
    parser.add_argument('--group_output_by_type', action='store_true',
                        help='If set, outputs are grouped by type (sr/, latents/) instead of by image (image_id/sr/, ...)')
    
    # Flags
    parser.add_argument("--encode_only", action="store_true", help="Only encode latents, don't sample")
    parser.add_argument("--save_latent", action="store_true", default=True, help="Save latent embeddings")
    parser.add_argument("--track_memory", action="store_true", help="Track VRAM usage")
    
    return parser.parse_args()


def setup_distributed():
    """Initialize distributed processing for SLURM or PyTorch Distributed."""
    # Check for SLURM environment (independent tasks)
    if 'SLURM_PROCID' in os.environ:
        rank = int(os.environ['SLURM_PROCID'])
        world_size = int(os.environ['SLURM_NTASKS'])
        torch.cuda.set_device(0) # Each task sees only its assigned GPU
        print(f"[Task {rank}/{world_size}] Running on GPU (SLURM independent tasks)")
        return rank, world_size
    
    # Distributed Data Parallel (DDP) check
    num_gpus = torch.cuda.device_count()
    if num_gpus > 1 and 'LOCAL_RANK' in os.environ:
        import torch.distributed as dist
        
        rank = int(os.environ['LOCAL_RANK'])
        world_size = int(os.environ.get('WORLD_SIZE', num_gpus))
        
        if 'MASTER_ADDR' not in os.environ: os.environ['MASTER_ADDR'] = 'localhost'
        if 'MASTER_PORT' not in os.environ: os.environ['MASTER_PORT'] = '29500'
        
        torch.cuda.set_device(rank)
        
        if not dist.is_initialized():
            dist.init_process_group(backend='nccl', init_method='env://', world_size=world_size, rank=rank)
            
        print(f"[GPU {rank}/{world_size}] Distributed process group initialized")
        return rank, world_size
    
    # Fallback
    print("Single GPU mode")
    return 0, 1


def main():
    args = parse_args()
    
    # Add ResShift to path (though likely redundant via SLURM PYTHONPATH)
    if args.resshift_path not in sys.path:
        sys.path.insert(0, args.resshift_path)
    
    # Setup distributed
    rank, world_size = setup_distributed()
    
    # Load configuration
    configs = OmegaConf.load(args.config_path)
    configs.model.ckpt_path = str(args.model_path)
    configs.autoencoder.ckpt_path = str(args.vqgan_path)
    configs.diffusion.params.sf = args.scale_factor
    
    # Only Rank 0 Prints Config
    if rank == 0:
        print("=" * 80)
        print("CACHED RESSHIFT INFERENCE (REFACTORED)")
        print("=" * 80)
        print(f"Config: {args.config_path}")
        print(f"Model: {args.model_path}")
        print(f"Ref HR Dir: {args.hr_dir}")
        print(f"Ref LR Dir: {args.input_dir}")
        print(f"Output: {args.output_dir}")
        print(f"Scale: {args.scale_factor}")
        print(f"Augmentations: {args.augmentation}")
        print("=" * 80)
    
    # Calculate chop params
    chop_size = args.chop_size * (4 // args.scale_factor)
    chop_stride = (args.chop_size - 64) * (4 // args.scale_factor) # heuristic
    
    # Initialize Sampler
    sampler = CachedResShiftSampler(
        configs,
        sf=args.scale_factor,
        chop_size=chop_size,
        chop_stride=chop_stride,
        chop_bs=1,
        use_amp=True,
        seed=args.seed,
        padding_offset=configs.model.params.get('lq_size', 64),
    )
    
    if rank == 0:
        print("Model loaded successfully.\n")

    # Initialize Results Tracker
    results_csv_path = Path(args.output_dir) / f"inference_results_gpu{rank}.csv"
    if results_csv_path.exists():
        tracker = ResultsTracker(csv_path=results_csv_path)
    else:
        tracker = ResultsTracker()
        tracker.csv_path = results_csv_path

    # Initialize Metrics
    metrics_computer = Metrics()
    
    # define metrics to compute
    # Only compute reference-based metrics If we have a valid HR reference
    reference_metrics = {'psnr', 'ssim', 'l1', 'l2', 'lpips', 'reflectance', 'spectral'} 
    # Add others as needed. If HR is missing, we exclude these.
    
    # --- Image Discovery ---
    # Preferred: Use HR dir to drive discovery.
    # Fallback: Use LR dir.
    
    if args.hr_dir and Path(args.hr_dir).is_dir():
        image_list = sorted(glob.glob(str(Path(args.hr_dir) / "*.png")))
        source_is_hr = True
    elif args.input_dir and Path(args.input_dir).is_dir():
        image_list = sorted(glob.glob(str(Path(args.input_dir) / "*.png")))
        source_is_hr = False
    else:
        raise ValueError("Must provide either valid --hr_dir or --input_dir containing .png images")

    # Subsampling
    if args.max_images is not None and len(image_list) > args.max_images:
        if args.selection_mode == 'slice':
            image_list = image_list[:args.max_images]
        elif args.selection_mode == 'random':
            rng = np.random.RandomState(args.seed)
            selected = rng.choice(image_list, size=args.max_images, replace=False)
            image_list = sorted(selected.tolist()) # Sort for consistency
    
    if rank == 0:
        print(f"Found {len(image_list)} images. Source is HR? {source_is_hr}")

    # Distribute work
    images_per_gpu = len(image_list) // world_size
    start_idx = rank * images_per_gpu
    end_idx = start_idx + images_per_gpu if rank < world_size - 1 else len(image_list)
    my_image_list = image_list[start_idx:end_idx]
    
    print(f"[GPU {rank}] Processing indices {start_idx}-{end_idx} ({len(my_image_list)} images)")
    
    # Process Loop
    images_per_batch = max(1, args.batch_size // args.num_samples)
    
    requested_augmentations = args.augmentation if isinstance(args.augmentation, list) else [args.augmentation]
    
    for aug_name in requested_augmentations:
        aug_fn = AUGMENTATIONS[aug_name]
        if rank == 0: print(f"\n--- Augmentation: {aug_name} ---")
        
        # Batching
        for i in range(0, len(my_image_list), images_per_batch):
            batch_img_paths = my_image_list[i : i + images_per_batch]
            
            # --- PREPARE INPUTS (Augment -> Downsample -> Save) ---
            processed_lr_paths = []
            processed_hr_paths = [] # May be None if no HR
            
            for img_path in batch_img_paths:
                img_name = Path(img_path).stem
                effective_name = f"{img_name}_{aug_name}" if aug_name != 'none' else img_name
                
                # Setup Directories
                # We use 'hr' and 'lr' subdirectories directly in output_dir structure as requested?
                # "output_dir/image_id/hr" and "output_dir/image_id/lr" was in the plan.
                
                if args.group_output_by_type:
                    hr_save_dir = Path(args.output_dir) / "hr"
                    lr_save_dir = Path(args.output_dir) / "lr"
                else:
                    hr_save_dir = Path(args.output_dir) / img_name / "hr"
                    lr_save_dir = Path(args.output_dir) / img_name / "lr"
                    
                hr_save_dir.mkdir(parents=True, exist_ok=True)
                lr_save_dir.mkdir(parents=True, exist_ok=True)
                
                hr_save_path = hr_save_dir / f"{effective_name}.png"
                lr_save_path = lr_save_dir / f"{effective_name}.png"
                
                # Logic Branch
                current_lr_path = None
                current_hr_path = None
                
                try:
                    if source_is_hr:
                        # 1. Load HR
                        # util_image reads as float32 RGB [0,1]
                        img_hr = util_image.imread(img_path, chn='rgb', dtype='float32')
                        
                        # 2. Augment HR
                        # aug_fn takes float32 RGB [0,1] numpy, returns varied
                        if aug_fn and aug_name != 'none':
                            if aug_name == "cloud_overlay":
                                # Needs tensor [1, C, H, W]
                                # Deterministic seed for Augmentation
                                import hashlib
                                name_hash = int(hashlib.sha256(img_name.encode('utf-8')).hexdigest(), 16) % (10**9)
                                aug_seed = args.seed + name_hash
                                
                                # util_image.img2tensor returns [1, 3, H, W] so no need to unsqueeze(0)
                                t = util_image.img2tensor(img_hr) # 1,3,H,W
                                t_aug = aug_fn(t, seed=aug_seed) # Should return tensor
                                # Convert back to numpy [H,W,C]
                                if isinstance(t_aug, torch.Tensor):
                                    img_hr_aug_np = util_image.tensor2img(t_aug, rgb2bgr=False, min_max=(0,1))
                                    # tensor2img returns uint8.
                                    img_hr_aug_uint8 = img_hr_aug_np
                                else:
                                    img_hr_aug_uint8 = (t_aug * 255).astype(np.uint8)
                            
                            else:
                                # Standard augmentation (Swap, Rotation, etc.)
                                img_hr_aug_np = aug_fn(img_hr)
                                img_hr_aug_uint8 = (img_hr_aug_np * 255).clip(0,255).astype(np.uint8)
                        else:
                            img_hr_aug_uint8 = (img_hr * 255).clip(0,255).astype(np.uint8)
                        
                        # 3. Save Augmented HR
                        # Save as RGB (util_image.imwrite handles RGB->BGR conversion by default)
                        util_image.imwrite(img_hr_aug_uint8, hr_save_path) 
                        current_hr_path = str(hr_save_path)
                        
                        # 4. Downsample to LR
                        # downsample_image returns BGR uint8 by default, but we want RGB for imwrite
                        img_lr_np_rgb = downsample_image(img_hr_aug_uint8, scale_factor=args.scale_factor, BGR=False)
                        util_image.imwrite(img_lr_np_rgb, lr_save_path)
                        current_lr_path = str(lr_save_path)
                        
                    else:
                        # Source is LR
                        # 1. Load LR
                        img_lr = util_image.imread(img_path, chn='rgb', dtype='float32')
                        
                        # 2. Augment LR
                        if aug_fn and aug_name != 'none':
                            if aug_name == "cloud_overlay":
                                 # Deterministic seed for Augmentation
                                 import hashlib
                                 name_hash = int(hashlib.sha256(img_name.encode('utf-8')).hexdigest(), 16) % (10**9)
                                 aug_seed = args.seed + name_hash
                                 
                                 # util_image.img2tensor returns [1, 3, H, W]
                                 t = util_image.img2tensor(img_lr)
                                 t_aug = aug_fn(t, seed=aug_seed)
                                 img_lr_aug_np = util_image.tensor2img(t_aug, rgb2bgr=False, min_max=(0,1))
                                 img_lr_aug_uint8 = img_lr_aug_np
                            elif aug_name == "channel_rotation":
                                 img_lr_aug_np = aug_fn(img_lr)
                                 img_lr_aug_uint8 = (img_lr_aug_np * 255).clip(0,255).astype(np.uint8)
                            else:
                                 img_lr_aug_uint8 = (img_lr * 255).clip(0,255).astype(np.uint8)
                        else:
                            img_lr_aug_uint8 = (img_lr * 255).clip(0,255).astype(np.uint8)
                            
                        # 3. Save Augmented LR
                        # 3. Save Augmented LR
                        # lr_save_dir already set up at start of loop
                        lr_save_path = lr_save_dir / f"{img_name}_{aug_name}.png"
                        
                        util_image.imwrite(img_lr_aug_uint8, lr_save_path)
                        current_lr_path = str(lr_save_path)
                        current_hr_path = None # No HR available
                    
                    processed_lr_paths.append(current_lr_path)
                    processed_hr_paths.append(current_hr_path)
                    
                except Exception as e:
                    print(f"Error preparing {img_name}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
                
            
            # --- INFERENCE ---
            if processed_lr_paths:
                # Pass explicit image IDs to ensure correct directory structure
                # processed_lr_paths corresponds to current batch
                # The image ID should be the ORIGINAL image name (without augmentation suffix)
                # stored in batch_img_paths stems.
                
                batch_ids = [Path(p).stem for p in batch_img_paths]
                
                # Unpack all returns including explicit sample paths
                latent_paths, all_sample_paths, all_seeds = sampler.inference_cached(
                    image_paths=processed_lr_paths,
                    output_dir=args.output_dir,
                    num_samples=args.num_samples,
                    encode_only=args.encode_only,
                    save_latent=args.save_latent,
                    latent_subdir='latents',
                    sr_subdir='sr',
                    seed_offset=0,
                    batch_size=args.batch_size,
                    track_memory=args.track_memory,
                    augmentation_fn=None, # Already augmented!
                    augmentation_name=aug_name,
                    image_ids=batch_ids, # Force correct directory output
                    group_output_by_type=args.group_output_by_type,
                )
            else:
                continue
            
            # --- TRACKING & METRICS ---
            if tracker:
                for idx, lr_path_str in enumerate(processed_lr_paths):
                    hr_path_str = processed_hr_paths[idx]
                    img_name = Path(batch_img_paths[idx]).stem # Original name
                    
                    # Output folder structure is based on IMG_NAME
                    image_out_dir = Path(args.output_dir) / img_name
                    
                    if aug_name != 'none':
                         eff_name = f"{img_name}_{aug_name}"
                    else:
                         eff_name = img_name
                    
                    # Find Latent
                    if idx < len(latent_paths):
                        l_path = latent_paths[idx]
                    else:
                        l_path = "error"
                    
                    # Find Samples - USE EXPLICIT PATHS
                    if idx < len(all_sample_paths):
                        sample_paths = [Path(p) for p in all_sample_paths[idx]]
                    else:
                        sample_paths = []
                    
                    # Compute Metrics ?
                    # Only if we have samples and HR
                    if not args.encode_only and sample_paths:
                        
                        tracker.add_inference_result(
                            image_id=img_name,
                            input_lr_path=lr_path_str, # Use LOCAL path
                            input_hr_path=hr_path_str, # Use LOCAL path
                            latent_path=str(l_path),
                            sample_paths=[str(p) for p in sample_paths],
                            seeds_used=all_seeds[idx] if idx < len(all_seeds) else [],
                            config_path=args.config_path,
                            model_path=args.model_path,
                            vqgan_path=args.vqgan_path,
                            scale_factor=args.scale_factor,
                            chop_size=args.chop_size,
                            augmentation=aug_name
                        )
                        
                        # INCREMENTAL SAVE
                        tracker.save()
                        
                        if hr_path_str and Path(hr_path_str).exists():
                            # Compute Metrics
                            try:
                                hr_tensor = metrics_computer.png_to_torch(hr_path_str)
                                lr_tensor = metrics_computer.png_to_torch(lr_path_str) # Consistency check
                                
                                for k, s_path in enumerate(sample_paths):
                                    sr_tensor = metrics_computer.png_to_torch(str(s_path))
                                    
                                    # Compute
                                    m_result = metrics_computer.compute_single(sr_tensor, hr_tensor, lr_tensor)
                                    
                                    # Handle LPIPS map
                                    extra_data = {}
                                    if 'lpips_error_map' in m_result:
                                        err_map = m_result.pop('lpips_error_map')
                                        
                                        if args.group_output_by_type:
                                            lpips_dir = Path(args.output_dir) / "lpips"
                                        else:
                                            lpips_dir = image_out_dir / "lpips"
                                            
                                        lpips_dir.mkdir(exist_ok=True)
                                        
                                        # Save PT
                                        pt_path = lpips_dir / f"{eff_name}_sample{k+1:03d}_lpips.pt"
                                        torch.save(err_map.cpu(), pt_path)
                                        extra_data['lpips_error_map_pt_path'] = str(pt_path)
                                        
                                        # Plotting Removed per user request
                                    
                                    tracker.update_metrics(
                                        image_id=img_name,
                                        sample_idx=k+1,
                                        metrics=m_result,
                                        extra_data=extra_data,
                                        augmentation=aug_name
                                    )
                                    
                                # INCREMENTAL SAVE (after metrics)
                                tracker.save()
                                
                            except Exception as e:
                                print(f"Error computing metrics for {img_name}: {e}")
                                import traceback
                                traceback.print_exc()
                        else:
                            # print(f"Skipping metrics for {img_name} (no HR)")
                            pass

    # Save final results
    if tracker:
        tracker.save()
        if rank == 0:
            print(f"\nFinal results saved to {tracker.csv_path}")

if __name__ == "__main__":
    main()
