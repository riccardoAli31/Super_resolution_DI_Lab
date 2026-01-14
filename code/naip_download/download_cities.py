import pandas as pd
import pystac_client
import requests
import os
from pathlib import Path
from typing import Tuple
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

def download_naip_for_location(lon: float, lat: float, output_dir: Path, location_id: str) -> dict:
    """
    Download NAIP imagery for a given location.
    Returns metadata about the download.
    """
    try:
        # Connect to STAC Catalog
        catalog = pystac_client.Client.open(
            "https://planetarycomputer.microsoft.com/api/stac/v1"
        )
        
        # Search for NAIP imagery
        search = catalog.search(
            collections=["naip"],
            intersects={"type": "Point", "coordinates": [lon, lat]},
            query={"gsd": {"eq": 1}},  # 1 meter resolution
            sortby=[{"field": "properties.datetime", "direction": "desc"}],
            max_items=1,
        )
        
        item_collection = search.item_collection()
        if len(item_collection) == 0:
            return {
                "status": "not_found",
                "location_id": location_id,
                "error": "No NAIP imagery at 1m resolution",
                "lon": lon,
                "lat": lat
            }
        
        item = item_collection[0]
        asset_href = item.assets["image"].href
        
        # Create filename with location ID prefix
        file_name = os.path.basename(asset_href)
        file_path = output_dir / file_name
        
        # Download the file
        response = requests.get(asset_href, stream=True, timeout=60)
        response.raise_for_status()
        
        with open(file_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        return {
            "status": "success",
            "location_id": location_id,
            "scene_id": item.id,
            "acquired": str(item.datetime),
            "file_name": file_name,
            "lon": lon,
            "lat": lat
        }
        
    except Exception as e:
        return {
            "status": "error",
            "location_id": location_id,
            "error": str(e),
            "lon": lon,
            "lat": lat
        }

def process_single_location(row_data: Tuple[int, pd.Series], output_path: Path, 
                           total: int, print_lock: Lock) -> dict:
    """
    Process a single location. Designed to be called by thread pool.
    
    Args:
        row_data: Tuple of (index, row) from pandas iterrows()
        output_path: Path to output directory
        total: Total number of locations (for progress display)
        print_lock: Lock for thread-safe printing
    """
    idx, row = row_data
    lon = float(row['longitude'])
    lat = float(row['latitude'])
    
    # Create a unique location identifier from coordinates
    location_id = f"loc_{idx:05d}_lon{lon:.4f}_lat{lat:.4f}".replace('.', 'p').replace('-', 'm')
    
    try:
        with print_lock:
            print(f"[{idx+1}/{total}] Processing location {idx} at ({lat:.4f}, {lon:.4f})")
        
        result = download_naip_for_location(lon, lat, output_path, location_id)
        
        with print_lock:
            if result["status"] == "success":
                print(f"  ✓ [{idx+1}/{total}] Success: {result['file_name']}")
            else:
                print(f"  ✗ [{idx+1}/{total}] {result['status'].upper()}: {result.get('error', 'Unknown error')}")
        
        return result
        
    except Exception as e:
        with print_lock:
            print(f"  ✗ [{idx+1}/{total}] ERROR for location {idx}: {e}")
        return {
            "status": "error",
            "location_id": location_id,
            "error": str(e),
            "lon": lon,
            "lat": lat
        }

def process_csv_and_download(
    input_csv: str,
    n_samples: int,
    output_csv: str = "sampled_locations.csv",
    output_dir: str = "naip_downloads",
    max_workers: int = 5
):
    """
    Sample N lines from CSV and download NAIP imagery for each location using multiple threads.
    
    Args:
        input_csv: Path to input CSV file with 'longitude' and 'latitude' columns
        n_samples: Number of rows to sample
        output_csv: Path to output CSV with sampled data
        output_dir: Directory to save downloaded TIF files
        max_workers: Maximum number of parallel download threads
    """
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    print(f"Reading CSV: {input_csv}")
    # Read CSV with comma delimiter (standard CSV)
    df = pd.read_csv(input_csv)
    
    # Verify required columns exist
    if 'longitude' not in df.columns or 'latitude' not in df.columns:
        raise ValueError("CSV must contain 'longitude' and 'latitude' columns")
    
    # Remove any rows with missing coordinates
    df = df.dropna(subset=['longitude', 'latitude'])
    print(f"Found {len(df)} valid locations with coordinates")
    
    # Sample N rows (sampling ensures no duplicates)
    if n_samples > len(df):
        print(f"Warning: Requested {n_samples} samples but CSV only has {len(df)} rows. Using all rows.")
        sampled_df = df.copy()
    else:
        sampled_df = df.sample(n=n_samples, random_state=42)
    
    # Reset index to get clean enumeration
    sampled_df = sampled_df.reset_index(drop=True)
    
    print(f"Sampled {len(sampled_df)} unique locations")
    
    # Save sampled data
    sampled_df.to_csv(output_csv, index=False)
    print(f"Saved sampled data to: {output_csv}")
    
    print(f"\nStarting downloads with {max_workers} parallel workers...")
    print("="*60)
    
    # Create a lock for thread-safe printing
    print_lock = Lock()
    
    # Process locations in parallel
    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_row = {
            executor.submit(process_single_location, (idx, row), output_path, 
                          len(sampled_df), print_lock): idx
            for idx, row in sampled_df.iterrows()
        }
        
        # Collect results as they complete
        for future in as_completed(future_to_row):
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                idx = future_to_row[future]
                with print_lock:
                    print(f"  ✗ Thread exception for row {idx}: {e}")
                results.append({
                    "status": "error",
                    "location_id": f"loc_{idx:05d}",
                    "error": f"Thread exception: {str(e)}"
                })
    
    # Save download results
    results_df = pd.DataFrame(results)
    results_csv = output_path / "download_results.csv"
    results_df.to_csv(results_csv, index=False)
    
    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    successful = len(results_df[results_df['status'] == 'success'])
    print(f"Total processed: {len(results)}")
    print(f"Successful downloads: {successful}")
    print(f"Failed downloads: {len(results) - successful}")
    print(f"\nResults saved to: {results_csv}")
    print(f"Downloaded files in: {output_path}")

if __name__ == "__main__":
    # Configuration
    INPUT_CSV = "/p/scratch/hai_1095/us_scenic_villages_coordinates.csv"  # CSV with longitude,latitude columns
    N_SAMPLES = 940  # Number of locations to sample
    OUTPUT_CSV = "small_settlements.csv"
    OUTPUT_DIR = "/p/scratch/hai_1095/NAIP_VILLAGES/original_tifs"
    MAX_WORKERS = 10  # Number of parallel download threads
    
    process_csv_and_download(
        input_csv=INPUT_CSV,
        n_samples=N_SAMPLES,
        output_csv=OUTPUT_CSV,
        output_dir=OUTPUT_DIR,
        max_workers=MAX_WORKERS
    )