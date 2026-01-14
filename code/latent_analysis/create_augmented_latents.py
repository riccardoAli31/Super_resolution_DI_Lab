import torch
import numpy as np
import os
import sys
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from omegaconf import OmegaConf

# Add paths
RESSHIFT_PATH = "/p/project1/hai_1121/new_folder/code/ResShift/"
sys.path.insert(0, RESSHIFT_PATH)
from utils import util_image

# Add UQ modules path
uq_path = str(Path(__file__).parent.parent / "UQ")
if uq_path not in sys.path:
    sys.path.append(uq_path)

# Add SatelliteCloudGenerator path
cloud_gen_path = str(Path(__file__).parent.parent / "SatelliteCloudGenerator")
if cloud_gen_path not in sys.path:
    sys.path.append(cloud_gen_path)

# Try importing ResultsTracker and CachedResShiftSampler
try:
    from modules.results_tracker import ResultsTracker
    from modules.cached_sampler import CachedResShiftSampler
except ImportError:
    # Try importing directly if modules is not a package in UQ
    sys.path.append(str(Path(__file__).parent.parent / "UQ" / "modules"))
    from results_tracker import ResultsTracker
    from cached_sampler import CachedResShiftSampler

# Import Cloud Simulator
try:
    from src.CloudSimulator import add_cloud
except ImportError:
    print("Warning: Could not import CloudSimulator. Cloud augmentation will fail.")

# Configuration
SOURCE_CSV = "/p/project1/hai_1121/workspace_timo/data/NAIP_FINAL/train_lq/clean_latents/inference_results.csv"
OUTPUT_BASE = "/p/project1/hai_1121/workspace_timo/data/NAIP_FINAL/train_lq/latents_of_augmented_lq"
CONFIG_PATH = "/p/project1/hai_1121/new_folder/code/ResShift/configs/degrade_swinunet_128_f4.yaml"
MODEL_PATH = "/p/project1/hai_1121/new_folder/models/resshift_bilinear_f4_300000.pth"
VQGAN_PATH = "/p/project1/hai_1121/new_folder/models/autoencoder_bilinear_f4_321500.pth"
SCALE = 4
NUM_SAMPLES = 1000
SEED = 42

def augment_channel_rotation(img):
    """
    Rotate channels: RGB -> GBR (0,1,2 -> 1,2,0)
    Args:
        img: Numpy array [H, W, C] in range [0, 1] (float32)
    Returns:
        Augmented image as Numpy array or Tensor
    """
    return img[:, :, [1, 2, 0]]

def augment_cloud(img):
    """
    Add synthetic clouds.
    Args:
        img: Numpy array [H, W, C] in range [0, 1] (float32)
    Returns:
        Augmented image as Tensor [1, C, H, W] in range [0, 1]
    """
    # Convert to tensor [C, H, W]
    img_tensor = torch.from_numpy(img.transpose(2, 0, 1)).float()
    # Add batch dim [1, C, H, W]
    img_tensor = img_tensor.unsqueeze(0)
    
    # Add cloud
    # Using default parameters for now
    cloudy_img = add_cloud(img_tensor)
    
    return cloudy_img

# Registry of augmentation functions
AUGMENTATIONS = {
    "channel_rotation": augment_channel_rotation,
    "cloud_overlay": augment_cloud,
}

def setup_sampler():
    print("Setting up CachedResShiftSampler...")
    
    # Ensure LOCAL_RANK is set for ResShift sampler init
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = '0'
        
    configs = OmegaConf.load(CONFIG_PATH)
    configs.model.ckpt_path = str(MODEL_PATH)
    configs.autoencoder.ckpt_path = str(VQGAN_PATH)
    configs.diffusion.params.sf = SCALE
    
    # Calculate chop info (defaulting to 512 as per previous scripts)
    chop_size_base = 512
    chop_stride = (chop_size_base - 64) * (4 // SCALE)
    chop_size = chop_size_base * (4 // SCALE)
    
    sampler = CachedResShiftSampler(
        configs,
        sf=SCALE,
        chop_size=chop_size,
        chop_stride=chop_stride,
        chop_bs=1,
        use_amp=True,
        seed=SEED,
        padding_offset=configs.model.params.get('lq_size', 64),
    )
    return sampler

def main():
    print(f"Loading source CSV from {SOURCE_CSV}")
    # Use pandas directly to avoid LatentLoader overhead/checks
    df = pd.read_csv(SOURCE_CSV)
    
    # Get all unique image IDs
    all_image_ids = sorted(df['image_id'].unique().tolist())
    print(f"Found {len(all_image_ids)} total images.")
    
    # Select subset deterministically
    rng = np.random.RandomState(SEED)
    if len(all_image_ids) > NUM_SAMPLES:
        selected_ids = rng.choice(all_image_ids, size=NUM_SAMPLES, replace=False)
        selected_ids = sorted(selected_ids) # Sort for consistency
    else:
        selected_ids = all_image_ids
        
    print(f"Selected {len(selected_ids)} images for augmentation.")
    
    # Setup sampler
    sampler = setup_sampler()
    
    # Process each augmentation
    for aug_name, aug_func in AUGMENTATIONS.items():
        print(f"\nProcessing augmentation: {aug_name}")
        
        aug_dir = Path(OUTPUT_BASE) / aug_name
        latents_dir = aug_dir / "latents"
        latents_dir.mkdir(parents=True, exist_ok=True)
        
        tracker = ResultsTracker(csv_path=None)
        tracker.csv_path = aug_dir / "inference_results.csv"
        
        for image_id in tqdm(selected_ids):
            try:
                # Get info from dataframe
                row = df[df['image_id'] == image_id].iloc[0]
                input_lr_path = row['input_lr_path']
                
                # Load image
                # util_image.imread returns [H, W, C] in [0, 1] (float32) if chn='rgb'
                img = util_image.imread(input_lr_path, chn='rgb', dtype='float32')
                
                # Apply augmentation
                img_aug = aug_func(img)
                
                # Handle different output types (numpy vs tensor)
                if isinstance(img_aug, np.ndarray):
                    # Convert to tensor for encoder
                    # img2tensor returns [1, C, H, W]
                    img_aug_tensor = util_image.img2tensor(img_aug).cuda()
                elif isinstance(img_aug, torch.Tensor):
                    img_aug_tensor = img_aug.cuda()
                    if img_aug_tensor.ndim == 3:
                        img_aug_tensor = img_aug_tensor.unsqueeze(0)
                
                # Normalize to [-1, 1] as expected by encoder
                # Assuming input was [0, 1]
                img_aug_tensor = (img_aug_tensor - 0.5) / 0.5
                
                # Encode
                # We pass the tensor directly to avoid reloading/reprocessing
                latent_dict = sampler.encode_image_to_latent(
                    image_path=None, 
                    image_tensor=img_aug_tensor
                )
                
                # Save latent
                save_path = latents_dir / f"{image_id}.pt"
                sampler.save_latent(latent_dict, save_path)
                
                # Add to tracker
                tracker.add_inference_result(
                    image_id=image_id,
                    input_lr_path=input_lr_path, # We track the ORIGINAL input path
                    latent_path=str(save_path),
                    sample_paths=[], # No samples
                    seeds_used=[SEED], 
                    config_path=CONFIG_PATH,
                    model_path=MODEL_PATH,
                    vqgan_path=VQGAN_PATH,
                    scale_factor=SCALE,
                    num_diffusion_steps=15, # Default
                    chop_size=512,
                )
                
            except Exception as e:
                print(f"Error processing {image_id}: {e}")
                import traceback
                traceback.print_exc()
                continue
                
        tracker.save()
        print(f"Saved results to {tracker.csv_path}")

if __name__ == "__main__":
    main()
