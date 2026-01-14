"""
Results tracking for cached inference with metrics support.

This module provides functionality to track inference results in a pandas DataFrame,
storing metadata about images, latents, samples, and placeholder columns for metrics.
"""

import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional, Union, Any
import json


class ResultsTracker:
    """
    Track inference results with metadata and metrics in a DataFrame.
    
    Structure (Concept 1: single-row-per-sample):
    - Each row represents one inference sample
    - Columns include paths, config, seed, and metric placeholders
    """
    
    # All available metrics from metrics.py
    METRIC_COLUMNS = [
        'reflectance',   # Reflectance norm consistency
        'spectral',      # Spectral angle distance (SAD)
        'spatial',       # Spatial alignment
        'synthesis',     # High-frequency detail introduction
        'ha_metric',     # Hallucination metric
        'om_metric',     # Omission metric
        'im_metric',     # Improvement metric
        'kl',           # Kullback-Leibler divergence
        'l1',           # L1 error (MAE)
        'l2',           # L2 error (MSE)
        'pbias',        # Percent bias
        'psnr',         # Peak signal-to-noise ratio
        'sad',          # Spectral angle distance
        'lpips',        # Perceptual similarity (scalar)
    ]
    
    def __init__(self, csv_path: Optional[Union[str, Path]] = None):
        """
        Initialize results tracker.
        
        Args:
            csv_path: Path to existing CSV file to load, or None for new tracker
        """
        self.csv_path = Path(csv_path) if csv_path else None
        
        if self.csv_path and self.csv_path.exists():
            self.df = pd.read_csv(self.csv_path)
            print(f"Loaded existing results: {len(self.df)} rows from {self.csv_path}")
        else:
            self.df = self._create_empty_dataframe()
            print("Created new results tracker")
    
    def _create_empty_dataframe(self) -> pd.DataFrame:
        """Create empty dataframe with all required columns."""
        columns = [
            # Identifiers
            'image_id',           # Base name of input image
            'augmentation',       # Augmentation applied to the image (e.g., 'none', 'channel_rotation')
            'sample_idx',         # Sample index (1, 2, 3, ...)
            'seed',               # Random seed used for diffusion
            
            # Paths
            'input_lr_path',      # Path to low-resolution input
            'input_hr_path',      # Path to high-resolution reference (if available)
            'latent_path',        # Path to cached latent embedding
            'sample_path',        # Path to this SR sample output
            'lpips_error_map_pt_path', # Path to LPIPS error map tensor
            'config_path',        # Path to model config file
            
            # Metadata
            'model_path',        # Path to diffusion model weights
            'vqgan_path',        # Path to VQGAN/autoencoder weights
            'scale_factor',      # Super-resolution scale factor (e.g., 4)
            'chop_size',         # Tile/chop size used
            
            # Timestamps
            'created_at',        # When this sample was generated
            
        ] + self.METRIC_COLUMNS  # Add all metric columns
        
        return pd.DataFrame(columns=columns)
    
    def add_inference_result(self, 
                            image_id: str,
                            input_lr_path: Union[str, Path],
                            latent_path: Union[str, Path],
                            sample_paths: List[Union[str, Path]],
                            config_path: Union[str, Path],
                            seeds_used: List[int],  # Changed to list of seeds
                            model_path: Union[str, Path],
                            vqgan_path: Union[str, Path],
                            input_hr_path: Optional[Union[str, Path]] = None,
                            scale_factor: int = 4,
                            chop_size: int = 512,
                            created_at: Optional[str] = None,
                            augmentation: str = 'none'):
        """
        Add inference results for one image (multiple samples).
        
        Args:
            image_id: Base name/identifier for the image
            input_lr_path: Path to input LR image
            latent_path: Path to cached latent file
            sample_paths: List of paths to generated SR samples
            config_path: Path to model config
            seeds_used: List of actual seeds used for each sample
            model_path: Path to model weights
            vqgan_path: Path to VQGAN weights
            input_hr_path: Optional path to HR reference
            scale_factor: SR scale factor
            chop_size: Tile size used
            created_at: Timestamp (ISO format), or None for current time
            augmentation: Name of augmentation applied
        """
        if created_at is None:
            from datetime import datetime
            created_at = datetime.now().isoformat()
        
        # Convert paths to strings for CSV storage
        input_lr_path = str(Path(input_lr_path).resolve())
        latent_path = str(Path(latent_path).resolve())
        config_path = str(Path(config_path).resolve())
        model_path = str(Path(model_path).resolve())
        vqgan_path = str(Path(vqgan_path).resolve())
        input_hr_path = str(Path(input_hr_path).resolve()) if input_hr_path else None
        
        # Create one row per sample with its corresponding seed
        # If sample_paths is empty (ENCODE_ONLY), we create one row with sample_idx=1
        num_samples = len(sample_paths)
        if num_samples == 0:
            # Create a single entry for the latent
            rows = []
            row = {
                'image_id': image_id,
                'sample_idx': 1, # Default to 1
                'input_lr_path': input_lr_path,
                'input_hr_path': input_hr_path,
                'latent_path': latent_path,
                'sample_path': pd.NA,
                'lpips_error_map_pt_path': pd.NA,
                'config_path': config_path,
                'seed': seeds_used[0] if seeds_used else 0,
                'model_path': model_path,
                'vqgan_path': vqgan_path,
                'scale_factor': scale_factor,
                'chop_size': chop_size,
                'created_at': created_at,
                'augmentation': augmentation,
            }
            # Initialize all metric columns with NaN
            for metric in self.METRIC_COLUMNS:
                row[metric] = pd.NA
            rows.append(row)
            
        else:
            rows = []
            for idx, (sample_path, seed) in enumerate(zip(sample_paths, seeds_used), start=1):
                sample_path = str(Path(sample_path).resolve())
                
                row = {
                    'image_id': image_id,
                    'sample_idx': idx,
                    'input_lr_path': input_lr_path,
                    'input_hr_path': input_hr_path,
                    'latent_path': latent_path,
                    'sample_path': sample_path,
                    'lpips_error_map_pt_path': pd.NA,
                    'config_path': config_path,
                    'seed': seed,  # Use the actual seed for this sample
                    'model_path': model_path,
                    'vqgan_path': vqgan_path,
                    'scale_factor': scale_factor,
                    'chop_size': chop_size,
                    'created_at': created_at,
                    'augmentation': augmentation,
                }
                
                # Initialize all metric columns with NaN
                for metric in self.METRIC_COLUMNS:
                    row[metric] = pd.NA
                
                rows.append(row)
        
        # Append to dataframe
        new_df = pd.DataFrame(rows)
        self.df = pd.concat([self.df, new_df], ignore_index=True)
        
        # print(f"Added {len(rows)} samples for image '{image_id}' (total rows: {len(self.df)})")
    
    def update_metrics(self, image_id: str, sample_idx: int, metrics: Dict[str, float], extra_data: Optional[Dict[str, Any]] = None, augmentation: str = 'none'):
        """
        Update metric values and extra data for a specific sample.
        
        Args:
            image_id: Image identifier
            sample_idx: Sample index (1-based)
            metrics: Dictionary of metric_name -> value
            extra_data: Dictionary of column_name -> value for non-metric updates
            augmentation: Augmentation name (part of unique key)
        """
        # Handle case where augmentation column might not exist in old CSVs
        if 'augmentation' not in self.df.columns:
             mask = (self.df['image_id'] == image_id) & (self.df['sample_idx'] == sample_idx)
        else:
             mask = (self.df['image_id'] == image_id) & (self.df['sample_idx'] == sample_idx) & (self.df['augmentation'] == augmentation)
        
        if not mask.any():
            print(f"Warning: No row found for image_id='{image_id}', sample_idx={sample_idx}")
            return
        
        # Update metric columns
        for metric_name, value in metrics.items():
            if metric_name in self.METRIC_COLUMNS:
                self.df.loc[mask, metric_name] = value
            else:
                print(f"Warning: Unknown metric '{metric_name}' ignored")
        
        # Update extra columns (e.g. paths)
        if extra_data:
            for col, value in extra_data.items():
                if col in self.df.columns:
                    self.df.loc[mask, col] = value
                else:
                    print(f"Warning: Unknown column '{col}' ignored")
        
        # print(f"Updated metrics for {image_id} sample {sample_idx}: {list(metrics.keys())}")
    
    def update_metrics_batch(self, updates: List[Dict]):
        """
        Batch update metrics for multiple samples.
        
        Args:
            updates: List of dicts with keys: 'image_id', 'sample_idx', 'metrics'
        """
        for update in updates:
            self.update_metrics(
                image_id=update['image_id'],
                sample_idx=update['sample_idx'],
                metrics=update['metrics']
            )
    
    def save(self, csv_path: Optional[Union[str, Path]] = None):
        """
        Save results to CSV.
        
        Args:
            csv_path: Path to save CSV, or None to use self.csv_path
        """
        save_path = Path(csv_path) if csv_path else self.csv_path
        
        if save_path is None:
            raise ValueError("No csv_path provided and no default path set")
        
        save_path.parent.mkdir(parents=True, exist_ok=True)
        self.df.to_csv(save_path, index=False)
        # print(f"Saved results to {save_path} ({len(self.df)} rows)")
        
        self.csv_path = save_path
    
    def get_dataframe(self) -> pd.DataFrame:
        """Get the underlying DataFrame."""
        return self.df.copy()
    
    def get_image_samples(self, image_id: str) -> pd.DataFrame:
        """Get all samples for a specific image."""
        return self.df[self.df['image_id'] == image_id].copy()
    
    def get_summary(self) -> Dict:
        """Get summary statistics about tracked results."""
        summary = {
            'total_samples': len(self.df),
            'total_images': self.df['image_id'].nunique(),
            'samples_per_image': self.df.groupby('image_id').size().mean(),
            'metrics_computed': {},
        }
        
        # Check which metrics have been computed
        for metric in self.METRIC_COLUMNS:
            non_null = self.df[metric].notna().sum()
            summary['metrics_computed'][metric] = {
                'count': int(non_null),
                'percentage': float(non_null / len(self.df) * 100) if len(self.df) > 0 else 0.0
            }
        
        return summary
    
    def print_summary(self):
        """Print human-readable summary."""
        summary = self.get_summary()
        print("\n" + "="*60)
        print("RESULTS TRACKER SUMMARY")
        print("="*60)
        print(f"Total samples: {summary['total_samples']}")
        print(f"Total images: {summary['total_images']}")
        print(f"Samples per image: {summary['samples_per_image']:.1f}")
        print("\nMetrics completion:")
        for metric, info in summary['metrics_computed'].items():
            print(f"  {metric:15s}: {info['count']:4d}/{summary['total_samples']} ({info['percentage']:5.1f}%)")
        print("="*60 + "\n")


def create_results_from_directory(output_base_dir: Union[str, Path],
                                  config_path: Union[str, Path],
                                  model_path: Union[str, Path],
                                  vqgan_path: Union[str, Path],
                                  input_lr_dir: Optional[Union[str, Path]] = None,
                                  input_hr_dir: Optional[Union[str, Path]] = None,
                                  seed: int = 12345,
                                  scale_factor: int = 4,
                                  chop_size: int = 512) -> ResultsTracker:
    """
    Create ResultsTracker by scanning existing cached inference output directory.
    
    Expected structure:
    output_base_dir/
        image_001/
            latents/
                image_001_latent.pt
            image_001_sample001.png
            image_001_sample002.png
            ...
        image_002/
            ...
    
    Args:
        output_base_dir: Base directory containing inference outputs
        config_path: Path to model config
        model_path: Path to model weights
        vqgan_path: Path to VQGAN weights
        input_lr_dir: Directory with input LR images
        input_hr_dir: Optional directory with HR references
        seed: Base seed used for inference
        scale_factor: SR scale factor
        num_diffusion_steps: Number of diffusion steps
        chop_size: Tile size
    
    Returns:
        ResultsTracker with all samples indexed
    """
    output_base_dir = Path(output_base_dir)
    tracker = ResultsTracker()
    
    # Scan for image directories
    image_dirs = [d for d in output_base_dir.iterdir() if d.is_dir()]
    print(f"Found {len(image_dirs)} image directories in {output_base_dir}")
    
    for image_dir in sorted(image_dirs):
        image_id = image_dir.name
        
        # Find latent file
        latent_dir = image_dir / 'latents'
        latent_files = list(latent_dir.glob('*_latent.pt')) if latent_dir.exists() else []
        
        if not latent_files:
            print(f"Warning: No latent file found for {image_id}, skipping")
            continue
        
        latent_path = latent_files[0]
        
        # Find sample files
        # Check in 'sr' subdirectory first (new structure)
        sr_dir = image_dir / 'sr'
        if sr_dir.exists() and sr_dir.is_dir():
            sample_files = sorted(sr_dir.glob(f'{image_id}_sample*.png'))
        else:
            # Fallback to old structure (flat in image_dir)
            sample_files = sorted(image_dir.glob(f'{image_id}_sample*.png'))
        
        if not sample_files:
            print(f"Warning: No sample files found for {image_id}, skipping")
            continue
        
        # Find input LR path
        # Try to find file starting with image_id in 'lr' subdir
        input_lr_path = None
        lr_dir = image_dir / 'lr'
        if lr_dir.exists():
             # Try to find file starting with image_id
             candidates = list(lr_dir.glob(f'{image_id}*.png'))
             if candidates:
                 input_lr_path = candidates[0]
        
        # Fallback to arguments
        if not input_lr_path and input_lr_dir:
            input_lr_dir = Path(input_lr_dir)
            candidates = list(input_lr_dir.glob(f'{image_id}.*'))
            input_lr_path = candidates[0] if candidates else None
        
        # Find input HR path
        input_hr_path = None
        hr_dir = image_dir / 'hr'
        if hr_dir.exists():
             # Try to find file starting with image_id
             candidates = list(hr_dir.glob(f'{image_id}*.png'))
             if candidates:
                 input_hr_path = candidates[0]

        # Fallback to arguments
        if not input_hr_path and input_hr_dir:
            input_hr_dir = Path(input_hr_dir)
            candidates = list(input_hr_dir.glob(f'{image_id}.*'))
            input_hr_path = candidates[0] if candidates else None
        
        # Generate seeds for each sample (base_seed + 0, 1, 2, ...)
        seeds_used = [seed + i for i in range(len(sample_files))]
        
        # Add to tracker
        tracker.add_inference_result(
            image_id=image_id,
            input_lr_path=input_lr_path if input_lr_path else "unknown",
            latent_path=latent_path,
            sample_paths=sample_files,
            config_path=config_path,
            seeds_used=seeds_used,  # Pass list of seeds
            model_path=model_path,
            vqgan_path=vqgan_path,
            input_hr_path=input_hr_path,
            scale_factor=scale_factor,
            chop_size=chop_size,
        )
    
    return tracker


if __name__ == '__main__':
    print("ResultsTracker module for cached inference results")
    print("Usage:")
    print("  tracker = ResultsTracker()")
    print("  tracker.add_inference_result(...)")
    print("  tracker.save('results.csv')")
