"""
Merge GPU-specific CSV files into a single results file.

This script combines results from multiple GPUs (inference_results_gpu0.csv, 
inference_results_gpu1.csv, etc.) into a single inference_results.csv file.

Usage:
    python merge_gpu_results.py [output_dir]
    
Example:
    python merge_gpu_results.py /p/project1/hai_1121/workspace_timo/cached_inference_outputs
"""

import pandas as pd
from pathlib import Path
import sys
import glob


def merge_gpu_results(output_dir: Path, output_filename: str = "inference_results.csv"):
    """
    Merge GPU-specific CSV files into one.
    
    Args:
        output_dir: Directory containing GPU-specific CSV files
        output_filename: Name for merged output file
    """
    output_dir = Path(output_dir)
    
    # Find all GPU-specific CSV files
    gpu_csvs = sorted(output_dir.glob("inference_results_gpu*.csv"))
    
    if not gpu_csvs:
        print(f"No GPU-specific CSV files found in {output_dir}")
        print("Looking for files matching: inference_results_gpu*.csv")
        return
    
    print(f"Found {len(gpu_csvs)} GPU result files:")
    for csv_file in gpu_csvs:
        print(f"  - {csv_file.name}")
    
    # Load and concatenate all dataframes
    dfs = []
    total_rows = 0
    
    for csv_file in gpu_csvs:
        df = pd.read_csv(csv_file)
        dfs.append(df)
        total_rows += len(df)
        print(f"  {csv_file.name}: {len(df)} rows, {df['image_id'].nunique()} images")
    
    # Combine all dataframes
    merged_df = pd.concat(dfs, ignore_index=True)
    
    # Sort by image_id and sample_idx for cleaner output
    merged_df = merged_df.sort_values(['image_id', 'sample_idx']).reset_index(drop=True)
    
    # Save merged results
    output_path = output_dir / output_filename
    merged_df.to_csv(output_path, index=False)
    
    print(f"\n✓ Merged results saved to: {output_path}")
    print(f"  Total rows: {len(merged_df)}")
    print(f"  Unique images: {merged_df['image_id'].nunique()}")
    print(f"  Samples per image: {merged_df.groupby('image_id').size().mode()[0]}")
    
    # Optionally backup individual GPU files
    backup_dir = output_dir / "gpu_csvs_backup"
    backup_dir.mkdir(exist_ok=True)
    
    for csv_file in gpu_csvs:
        backup_path = backup_dir / csv_file.name
        csv_file.rename(backup_path)
    
    print(f"\n✓ Moved GPU-specific files to: {backup_dir}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        output_dir = Path(sys.argv[1])
    else:
        # Default path
        output_dir = Path("/p/project1/hai_1121/workspace_timo/cached_inference_outputs")
    
    if not output_dir.exists():
        print(f"Error: Directory not found: {output_dir}")
        sys.exit(1)
    
    print("=" * 60)
    print("MERGING GPU RESULTS")
    print("=" * 60)
    print(f"Output directory: {output_dir}")
    print()
    
    merge_gpu_results(output_dir)
    
    print("=" * 60)
    print("MERGE COMPLETE")
    print("=" * 60)
