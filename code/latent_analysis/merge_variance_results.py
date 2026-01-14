
import torch
import pandas as pd
from pathlib import Path

# Configuration
BASE_INFERENCE_DIR = Path("/p/project1/hai_1121/new_folder/inference")
DATASETS = [
    "NAIP_FINAL_random_1000",
    "NAIP_FINAL_random_1000_cloud_overlay",
    "NAIP_FINAL_random_1000_channel_swap_bgr",
    "NAIP_FINAL_random_1000_channel_swap_gbr",
    "NAIP_FINAL_random_1000_channel_swap_brg"
]

def merge_dataset_variance(dataset_name):
    print(f"Merging results for {dataset_name}...")
    output_dir = BASE_INFERENCE_DIR / dataset_name / "variance_shards"
    csv_path = BASE_INFERENCE_DIR / dataset_name / "inference_results.csv"
    
    if not output_dir.exists():
        print(f"No shard directory found for {dataset_name}")
        return

    # Collect all shards
    full_variance_map = {}
    shard_files = list(output_dir.glob("variance_part_*.pt"))
    print(f"Found {len(shard_files)} shards.")
    
    for sf in shard_files:
        try:
            shard_map = torch.load(sf)
            full_variance_map.update(shard_map)
        except Exception as e:
            print(f"Error loading shard {sf}: {e}")
            
    if not full_variance_map:
        print("No variance data loaded.")
        return
        
    print(f"Total unique images with variance: {len(full_variance_map)}")
    
    # Merge into CSV
    if not csv_path.exists():
        print("CSV not found.")
        return
        
    df = pd.read_csv(csv_path)
    df['variance'] = df['image_id'].map(full_variance_map)
    df.to_csv(csv_path, index=False)
    print(f"Updated {csv_path} successfully.")

if __name__ == "__main__":
    for ds in DATASETS:
        merge_dataset_variance(ds)
