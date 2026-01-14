"""
Latent Loader Module

This module provides functionality to load inference results DataFrames and 
their associated latent representations for analysis.

Usage:
    from latent_loader import LatentLoader
    
    loader = LatentLoader('path/to/inference_results.csv')
    
    # Load all latents for a specific image
    latents = loader.load_latents_for_image('15043')
    
    # Load latent dict for specific sample
    latent_dict = loader.load_latent('15043', sample_idx=1)
    
    # Get all unique images
    images = loader.get_unique_images()
    
    # Filter dataframe
    df_filtered = loader.filter_by_image(['15043', '15044'])
"""

import pandas as pd
import torch
from pathlib import Path
from typing import Dict, List, Optional, Union, Any
import warnings
from PIL import Image
import torchvision.transforms as T
from torch.utils.data import Dataset

AUGMENTATION_SUFFIXES = [
    '_channel_swap_bgr', 
    '_channel_swap_gbr', 
    '_channel_swap_brg', 
    '_cloud_overlay',
]

class LatentLoader:
    """
    Load and manage inference results with latent representations.
    
    Attributes:
        df: DataFrame containing inference results
        csv_path: Path to the results CSV file
    """
    
    def __init__(self, csv_path: Union[str, Path]):
        """
        Initialize latent loader with results CSV.
        
        Args:
            csv_path: Path to inference_results.csv file
            
        Raises:
            FileNotFoundError: If CSV file doesn't exist
            ValueError: If CSV is empty or malformed
        """
        self.csv_path = Path(csv_path)
        
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Results CSV not found: {self.csv_path}")
        
        # Load the dataframe
        self.df = pd.read_csv(self.csv_path)
        
        if len(self.df) == 0:
            raise ValueError(f"Results CSV is empty: {self.csv_path}")
        
        # Validate required columns
        required_cols = ['image_id', 'sample_idx', 'latent_path', 'sample_path', 'seed']
        missing_cols = [col for col in required_cols if col not in self.df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        print(f"Loaded {len(self.df)} inference results from {self.csv_path}")
        print(f"Unique images: {self.df['image_id'].nunique()}")
        print(f"Samples per image: {self.df.groupby('image_id').size().mode()[0]}")
    
    def get_unique_images(self) -> List[str]:
        """
        Get list of unique image IDs in the dataset (including augmented versions).
        
        Returns:
            List of image IDs (sorted)
        """
        return sorted(self.df['image_id'].unique().tolist())

    def is_augmented(self, image_id: str) -> bool:
        """Check if an image ID represents an augmented version."""
        return any(image_id.endswith(suffix) for suffix in AUGMENTATION_SUFFIXES)

    def get_base_image_id(self, image_id: str) -> str:
        """Get the original image ID by stripping augmentation suffix."""
        for suffix in AUGMENTATION_SUFFIXES:
            if image_id.endswith(suffix):
                return image_id[:-len(suffix)]
        return image_id

    def get_clean_images(self) -> List[str]:
        """Get list of unique image IDs excluding augmented versions."""
        all_ids = self.get_unique_images()
        return [iid for iid in all_ids if not self.is_augmented(iid)]

    
    def get_samples_for_image(self, image_id: str) -> pd.DataFrame:
        """
        Get all samples for a specific image.
        
        Args:
            image_id: Image identifier
            
        Returns:
            DataFrame with all samples for this image
        """
        return self.df[self.df['image_id'] == image_id].copy()
    
    def filter_by_image(self, image_ids: Union[str, List[str]]) -> pd.DataFrame:
        """
        Filter dataframe to specific images.
        
        Args:
            image_ids: Single image ID or list of image IDs
            
        Returns:
            Filtered DataFrame
        """
        if isinstance(image_ids, str):
            image_ids = [image_ids]
        return self.df[self.df['image_id'].isin(image_ids)].copy()
    
    def load_latent(self, image_id: str, sample_idx: Optional[int] = None) -> Dict[str, torch.Tensor]:
        """
        Load latent dictionary for a specific image (and optionally sample).
        
        Note: All samples from the same image share the same latent encoding,
        so sample_idx only affects which row we read the path from.
        
        Args:
            image_id: Image identifier
            sample_idx: Sample index (1-based). If None, uses first sample's path.
            
        Returns:
            Dictionary with keys: 'z_y', 'y0', 'padding_info', 'mask'
            
        Raises:
            ValueError: If image_id not found or sample_idx invalid
            FileNotFoundError: If latent file doesn't exist
        """
        # Get samples for this image
        samples = self.get_samples_for_image(image_id)
        
        if len(samples) == 0:
            raise ValueError(f"No samples found for image_id: {image_id}")
        
        # Select specific sample or first one
        if sample_idx is not None:
            row = samples[samples['sample_idx'] == sample_idx]
            if len(row) == 0:
                raise ValueError(f"Sample {sample_idx} not found for image {image_id}")
            row = row.iloc[0]
        else:
            row = samples.iloc[0]
        
        latent_path = Path(row['latent_path'])
        
        if not latent_path.exists():
            raise FileNotFoundError(f"Latent file not found: {latent_path}")
        
        # Load the latent dict
        latent_dict = torch.load(latent_path, map_location='cpu')
        
        return latent_dict
    
    def load_latents_for_images(self, image_ids: Union[str, List[str]]) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Load latents for multiple images.
        
        Args:
            image_ids: Single image ID or list of image IDs
            
        Returns:
            Dictionary mapping image_id -> latent_dict
        """
        if isinstance(image_ids, str):
            image_ids = [image_ids]
        
        latents = {}
        for img_id in image_ids:
            try:
                latents[img_id] = self.load_latent(img_id)
            except (ValueError, FileNotFoundError) as e:
                warnings.warn(f"Failed to load latent for {img_id}: {e}")
        
        return latents
    
    def load_all_latents(self) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Load latents for all images in the dataset.
        
        Returns:
            Dictionary mapping image_id -> latent_dict
        """
        return self.load_latents_for_images(self.get_unique_images())
    
    def get_latent_info(self, image_id: str) -> Dict[str, Any]:
        """
        Get information about a latent without loading the full tensor.
        
        Args:
            image_id: Image identifier
            
        Returns:
            Dictionary with latent metadata (shapes, dtypes, etc.)
        """
        latent_dict = self.load_latent(image_id)
        
        info = {}
        for key, value in latent_dict.items():
            if isinstance(value, torch.Tensor):
                info[key] = {
                    'shape': tuple(value.shape),
                    'dtype': str(value.dtype),
                    'device': str(value.device),
                    'size_mb': value.element_size() * value.nelement() / (1024 * 1024)
                }
            elif isinstance(value, dict):
                info[key] = {k: type(v).__name__ for k, v in value.items()}
            else:
                info[key] = type(value).__name__
        
        return info
    
    def get_dataset_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the dataset.
        
        Returns:
            Dictionary with dataset statistics
        """
        stats = {
            'total_samples': len(self.df),
            'unique_images': self.df['image_id'].nunique(),
            'samples_per_image': self.df.groupby('image_id').size().describe().to_dict(),
            'seeds_used': sorted(self.df['seed'].unique().tolist()),
            'seed_range': (self.df['seed'].min(), self.df['seed'].max()),
            'models': {
                'diffusion': self.df['model_path'].iloc[0] if len(self.df) > 0 else None,
                'vqgan': self.df['vqgan_path'].iloc[0] if len(self.df) > 0 else None,
            },
            'config': {
                'scale_factor': self.df['scale_factor'].iloc[0] if len(self.df) > 0 else None,
                'chop_size': self.df['chop_size'].iloc[0] if len(self.df) > 0 else None,
            }
        }
        
        # Check if any metrics are populated
        metric_cols = ['reflectance', 'spectral', 'spatial', 'synthesis', 'ha_metric', 
                      'om_metric', 'im_metric', 'kl', 'l1', 'l2', 'pbias', 'psnr', 'sad', 'lpips']
        available_metrics = [col for col in metric_cols if col in self.df.columns]
        populated_metrics = [col for col in available_metrics if self.df[col].notna().any()]
        
        stats['metrics'] = {
            'available_columns': available_metrics,
            'populated_columns': populated_metrics,
            'completion_rate': len(populated_metrics) / len(available_metrics) if available_metrics else 0.0
        }
        
        return stats
    
    def print_summary(self):
        """Print a summary of the loaded dataset."""
        stats = self.get_dataset_stats()
        
        print("=" * 60)
        print("DATASET SUMMARY")
        print("=" * 60)
        print(f"Total samples: {stats['total_samples']}")
        print(f"Unique images: {stats['unique_images']}")
        print(f"Samples per image: {int(stats['samples_per_image']['mean'])} (avg)")
        print(f"Seed range: {stats['seed_range'][0]} - {stats['seed_range'][1]}")
        print(f"\nMetrics populated: {len(stats['metrics']['populated_columns'])}/{len(stats['metrics']['available_columns'])}")
        if stats['metrics']['populated_columns']:
            print(f"  - {', '.join(stats['metrics']['populated_columns'])}")
        print("=" * 60)

    def load_image(self, image_path: Union[str, Path]) -> torch.Tensor:
        """
        Load an image and convert to tensor [-1, 1].
        """
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
            
        img = Image.open(image_path).convert('RGB')
        transform = T.Compose([
            T.ToTensor(), # [0, 1]
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]) # [-1, 1]
        ])
        return transform(img)

    def load_gt_image(self, image_id: str, hr_dir: Union[str, Path]) -> torch.Tensor:
        """
        Load Ground Truth image for a given image_id.
        Result might be the augmented GT (if found) or base GT (fallback).
        """
        hr_dir = Path(hr_dir)
        # Try multiple extensions
        valid_exts = ['.png', '.tif', '.tiff', '.jpg', '.jpeg']
        
        # 1. Try exact match (e.g. img_cloud_overlay.png)
        for ext in valid_exts:
            gt_path = hr_dir / f"{image_id}{ext}"
            if gt_path.exists():
                return self.load_image(gt_path)
        
        # 2. Fallback: Try base image if augmented
        if self.is_augmented(image_id):
            base_id = self.get_base_image_id(image_id)
            for ext in valid_exts:
                gt_path = hr_dir / f"{base_id}{ext}"
                if gt_path.exists():
                    return self.load_image(gt_path)
                
        raise FileNotFoundError(f"GT image not found for {image_id} (or base) in {hr_dir}")

    def load_sr_image(self, image_id: str, sample_idx: int) -> torch.Tensor:
        """
        Load SR image for a given image_id and sample_idx.
        """
        samples = self.get_samples_for_image(image_id)
        row = samples[samples['sample_idx'] == sample_idx]
        if len(row) == 0:
            raise ValueError(f"Sample {sample_idx} not found for image {image_id}")
        
        sr_path = row.iloc[0]['sample_path']
        return self.load_image(sr_path)

    def load_error_map(self, image_id: str, sample_idx: int) -> torch.Tensor:
        """
        Load LPIPS error map for a given image_id and sample_idx.
        Returns tensor of shape [1, H, W] (or [H, W] depending on save format).
        """
        samples = self.get_samples_for_image(image_id)
        row = samples[samples['sample_idx'] == sample_idx]
        if len(row) == 0:
            raise ValueError(f"Sample {sample_idx} not found for image {image_id}")
        
        sr_path = Path(row.iloc[0]['sample_path'])
        
        # Try to get explicitly stored path first
        if 'lpips_error_map_pt_path' in row.columns and pd.notna(row.iloc[0]['lpips_error_map_pt_path']):
             error_map_path = Path(row.iloc[0]['lpips_error_map_pt_path'])
        else:
             # Fallback logic (incorrect for current pipeline but kept for legacy)
             error_map_path = sr_path.with_name(f"{sr_path.stem}_lpips.pt")
        
        if not error_map_path.exists():
            raise FileNotFoundError(f"Error map not found: {error_map_path}")
            
        return torch.load(error_map_path, map_location='cpu')


class LatentOnlyDataset(Dataset):
    """
    Dataset that yields only the clean latent representations [3, H, W].
    Iterates over unique images since latents are per-image.
    """
    def __init__(self, loader: LatentLoader, image_ids: Optional[List[str]] = None):
        self.loader = loader
        if image_ids is None:
             self.image_ids = self.loader.get_unique_images()
        else:
             self.image_ids = image_ids

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        
        # Load Latent
        # We can use sample_idx=1 (or any valid sample) to get the path
        # But load_latent handles finding a valid sample row internally if we don't specify sample_idx?
        # Actually load_latent with sample_idx=None uses the first sample found.
        latent_dict = self.loader.load_latent(image_id)
        z_y = latent_dict['z_y'].squeeze(0) # Remove batch dim if present [C, H, W]
        
        return z_y


class LatentTrainingDataset(Dataset):
    """
    Dataset that yields (Latent, Ground_Truth_Image, SR_Image) triplets.
    """
    def __init__(self, loader: LatentLoader, hr_dir: Union[str, Path]):
        self.loader = loader
        self.hr_dir = Path(hr_dir)
        self.samples = self.loader.df.to_dict('records')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample_info = self.samples[idx]
        image_id = sample_info['image_id']
        sample_idx = sample_info['sample_idx']
        
        # Load Latent
        latent_dict = self.loader.load_latent(image_id, sample_idx)
        z_y = latent_dict['z_y'].squeeze(0) # Remove batch dim if present [C, H, W]
        
        # Load GT
        gt_image = self.loader.load_gt_image(image_id, self.hr_dir)
        
        # Load SR
        # Load SR
        sr_image = self.loader.load_sr_image(image_id, sample_idx)
        
        # Load Error Map
        target_valid = True
        try:
            error_map = self.loader.load_error_map(image_id, sample_idx)
            # Ensure shape is [1, H, W]
            if error_map.ndim == 2:
                error_map = error_map.unsqueeze(0)
        except FileNotFoundError:
            # Return dummy tensor for collation compatibility
            # Shape should match expected output [1, H, W]
            # We use the shape of z_y (latent) to infer H, W, but latent is downsampled.
            # We can use SR image shape.
            c, h, w = sr_image.shape
            error_map = torch.full((1, h, w), -1.0)
            target_valid = False
        
        return {
            'latent': z_y,
            'gt': gt_image,
            'sr': sr_image,
            'error_map': error_map,
            'target_valid': torch.tensor(target_valid), # Convert to tensor for collation
            'image_id': image_id,
            'sample_idx': sample_idx
        }


# Convenience functions for quick loading
def load_results(csv_path: Union[str, Path]) -> LatentLoader:
    """
    Quick function to load results.
    
    Args:
        csv_path: Path to inference_results.csv
        
    Returns:
        LatentLoader instance
    """
    return LatentLoader(csv_path)


def load_latent(csv_path: Union[str, Path], image_id: str) -> Dict[str, torch.Tensor]:
    """
    Quick function to load a single latent.
    
    Args:
        csv_path: Path to inference_results.csv
        image_id: Image identifier
        
    Returns:
        Latent dictionary
    """
    loader = LatentLoader(csv_path)
    return loader.load_latent(image_id)


if __name__ == "__main__":
    # Example usage
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python latent_loader.py <path_to_inference_results.csv>")
        sys.exit(1)
    
    csv_path = sys.argv[1]
    
    # Load and print summary
    loader = LatentLoader(csv_path)
    loader.print_summary()
    
    # Show example latent info
    images = loader.get_unique_images()
    if images:
        print(f"\nExample latent info for image '{images[0]}':")
        info = loader.get_latent_info(images[0])
        for key, value in info.items():
            print(f"  {key}: {value}")
