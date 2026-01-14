import torch
from torch.utils.data import DataLoader
import numpy as np
import os
from pathlib import Path
import joblib

# Import from our new modules package
from modules.latent_loader import LatentLoader, LatentOnlyDataset
from modules.density import compute_global_stats, compute_global_stats_gap, fit_gmm

# --- Configuration ---
CSV_PATH = "/p/project1/hai_1121/new_folder/inference/NAIP_FINAL_random_1000/inference_results.csv"
STATS_DIR = Path("data")

def main():
    print(f"Loading results from {CSV_PATH}")
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")
        
    loader = LatentLoader(CSV_PATH)
    
    # Filter for clean images only using the helper we added
    print("Creating LatentOnlyDataset (Clean only)...")
    clean_ids = loader.get_clean_images()
    print(f"Found {len(clean_ids)} clean images out of {len(loader.get_unique_images())} total.")
    
    dataset = LatentOnlyDataset(loader, image_ids=clean_ids)
    
    # Use fewer workers if on CPU to avoid overhead/issues
    num_workers = 4
    batch_size = 32
    
    # Ensure data directory exists
    STATS_DIR.mkdir(exist_ok=True, parents=True)
    
    # --- 1. Compute Pixel-wise Stats ---
    print("\n=== Computing Pixel-wise Stats ===")
    dataloader_pixel = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    mean_pixel, inv_cov_pixel = compute_global_stats(dataloader_pixel)
    
    save_path_pixel = STATS_DIR / "mahalanobis_stats_pixel.pt"
    torch.save({"mean": mean_pixel, "inv_cov": inv_cov_pixel}, save_path_pixel)
    print(f"Pixel-wise stats saved to {save_path_pixel}")
    
    # --- 2. Compute GAP Stats ---
    print("\n=== Computing GAP Stats ===")
    # Can increase batch size for GAP significantly as it reduces memory usage immediately
    dataloader_gap = DataLoader(dataset, batch_size=batch_size*2, shuffle=False, num_workers=num_workers)
    mean_gap, inv_cov_gap = compute_global_stats_gap(dataloader_gap)
    
    save_path_gap = STATS_DIR / "mahalanobis_stats_gap.pt"
    torch.save({"mean": mean_gap, "inv_cov": inv_cov_gap}, save_path_gap)
    print(f"GAP stats saved to {save_path_gap}")
    
    # --- 3. Fit GMMs ---
    print("\n=== Fitting GMMs ===")
    dataloader_gmm = DataLoader(dataset, batch_size=batch_size*2, shuffle=False, num_workers=num_workers)
    
    # K=5
    print("\nFitting GMM (K=5)...")
    gmm_k5 = fit_gmm(dataloader_gmm, n_components=5)
    joblib.dump(gmm_k5, STATS_DIR / "gmm_k5.joblib")
    print(f"Saved GMM K=5 to {STATS_DIR / 'gmm_k5.joblib'}")
    
    # K=10
    print("\nFitting GMM (K=10)...")
    gmm_k10 = fit_gmm(dataloader_gmm, n_components=10)
    joblib.dump(gmm_k10, STATS_DIR / "gmm_k10.joblib")
    print(f"Saved GMM K=10 to {STATS_DIR / 'gmm_k10.joblib'}")

    # K=20
    print("\nFitting GMM (K=20)...")
    gmm_k20 = fit_gmm(dataloader_gmm, n_components=20)
    joblib.dump(gmm_k20, STATS_DIR / "gmm_k20.joblib")
    print(f"Saved GMM K=20 to {STATS_DIR / 'gmm_k20.joblib'}")

    print("\nAll stats and models prepared successfully.")

if __name__ == "__main__":
    main()
