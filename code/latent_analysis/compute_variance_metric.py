
import os
import torch
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from PIL import Image
import torchvision.transforms as T

import argparse
import os
import numpy as np
BASE_INFERENCE_DIR = Path("/p/project1/hai_1121/new_folder/inference")
DATASETS = [
    "NAIP_FINAL_random_1000",
    "NAIP_FINAL_random_1000_cloud_overlay",
    "NAIP_FINAL_random_1000_channel_swap_bgr",
    "NAIP_FINAL_random_1000_channel_swap_gbr",
    "NAIP_FINAL_random_1000_channel_swap_brg"
]

def load_image(path):
    return Image.open(path).convert("RGB")

def compute_variance_for_dataset(dataset_name, shard_id=0, num_shards=1):
    csv_path = BASE_INFERENCE_DIR / dataset_name / "inference_results.csv"
    if not csv_path.exists():
        print(f"Skipping {dataset_name}: CSV not found.")
        return

    print(f"Processing {dataset_name} (Shard {shard_id}/{num_shards})...")
    df = pd.read_csv(csv_path)
    
    unique_ids = df['image_id'].unique()
    
    # Sharding logic: split unique_ids
    unique_ids_shard = np.array_split(unique_ids, num_shards)[shard_id]
    print(f"Shard {shard_id} processing {len(unique_ids_shard)} images.")
    
    variance_map = {}
    to_tensor = T.ToTensor()
    
    for img_id in tqdm(unique_ids_shard, desc=f"Shard {shard_id}"):
        rows = df[df['image_id'] == img_id]

        if len(rows) < 2:
            variance_map[img_id] = 0.0
            continue
            
        # Load all samples
        tensors = []
        for _, row in rows.iterrows():
            sample_path = row['sample_path']
            try:
                img = load_image(sample_path)
                tensors.append(to_tensor(img))
            except Exception as e:
                print(f"Error loading {sample_path}: {e}")
        
        if not tensors:
            variance_map[img_id] = 0.0
            continue
            
        # Stack: [N, C, H, W]
        stack = torch.stack(tensors)
        
        # Calculate variance across N dimension (dim=0)
        # var: [C, H, W]
        var_map = torch.var(stack, dim=0)
        
        # Mean variance score
        mean_var = var_map.mean().item()
        variance_map[img_id] = mean_var
        
    # Save partial results
    output_dir = BASE_INFERENCE_DIR / dataset_name / "variance_shards"
    output_dir.mkdir(exist_ok=True)
    shard_path = output_dir / f"variance_part_{shard_id}.pt"
    torch.save(variance_map, shard_path)
    print(f"Saved partial results to {shard_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard_id", type=int, default=None)
    parser.add_argument("--num_shards", type=int, default=1) # Default to 1 if not distributed
    args = parser.parse_args()
    
    # SLURM integration: Override with environment variables if present
    if 'SLURM_PROCID' in os.environ:
        shard_id = int(os.environ['SLURM_PROCID'])
        print(f"Detected SLURM_PROCID: {shard_id}")
    else:
        shard_id = args.shard_id if args.shard_id is not None else 0
        
    # SLURM_NTASKS is often set for the job
    if 'SLURM_NTASKS' in os.environ:
        num_shards = int(os.environ['SLURM_NTASKS'])
        print(f"Detected SLURM_NTASKS: {num_shards}")
    else:
        num_shards = args.num_shards

    print(f"Running as Shard {shard_id} / {num_shards}")
    
    for ds in DATASETS:
        compute_variance_for_dataset(ds, shard_id, num_shards)
