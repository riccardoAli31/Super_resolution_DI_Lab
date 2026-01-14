import sys
import os
from pathlib import Path
import glob
import pandas as pd
from tqdm import tqdm

# Add parent directory to path to import modules
sys.path.append(str(Path(__file__).parent))
from modules.results_tracker import ResultsTracker

# Configuration
OUTPUT_DIR = "/p/project1/hai_1121/workspace_timo/data/NAIP_FINAL/train_lq/clean_latents"
INPUT_DIR = "/p/project1/hai_1121/new_folder/data/NAIP_FINAL/train_lq"
CONFIG_PATH = "/p/project1/hai_1121/new_folder/code/ResShift/configs/degrade_swinunet_128_f4.yaml"
MODEL_PATH = "/p/project1/hai_1121/new_folder/models/resshift_bilinear_f4_300000.pth"
VQGAN_PATH = "/p/project1/hai_1121/new_folder/models/autoencoder_bilinear_f4_321500.pth"
SCALE = 4
CHOP_SIZE = 512
NUM_DIFFUSION_STEPS = 15 # Default from config, hardcoded here for simplicity or load config

def fix_csv():
    print(f"Scanning {OUTPUT_DIR} for latents...")
    
    # Initialize tracker
    tracker = ResultsTracker()
    tracker.csv_path = Path(OUTPUT_DIR) / "inference_results.csv"
    
    # Find all image directories
    # Structure: OUTPUT_DIR / image_id / latents / image_id.pt
    # Or: OUTPUT_DIR / image_id / latents / latent.pt ? 
    # Let's check the structure created by cached_sampler.
    # It seems to be: output_dir / image_name / latent_subdir / image_name.pt
    
    image_dirs = sorted([d for d in Path(OUTPUT_DIR).iterdir() if d.is_dir()])
    print(f"Found {len(image_dirs)} potential image directories.")
    
    count = 0
    for img_dir in tqdm(image_dirs):
        img_name = img_dir.name
        latent_dir = img_dir / "latents"
        
        if not latent_dir.exists():
            continue
            
        # Look for .pt file
        latent_files = list(latent_dir.glob("*.pt"))
        if not latent_files:
            continue
            
        latent_path = latent_files[0]
        input_path = Path(INPUT_DIR) / f"{img_name}.png"
        
        # Add to tracker
        tracker.add_inference_result(
            image_id=img_name,
            input_lr_path=str(input_path),
            latent_path=str(latent_path),
            sample_paths=[], # No samples
            seeds_used=[0], # Dummy seed
            config_path=CONFIG_PATH,
            model_path=MODEL_PATH,
            vqgan_path=VQGAN_PATH,
            scale_factor=SCALE,
            num_diffusion_steps=NUM_DIFFUSION_STEPS,
            chop_size=CHOP_SIZE,
        )
        count += 1
        
    print(f"Added {count} entries to tracker.")
    tracker.save()
    print(f"Saved CSV to {tracker.csv_path}")

if __name__ == "__main__":
    fix_csv()
