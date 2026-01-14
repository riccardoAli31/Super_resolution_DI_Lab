
import torch
import numpy as np
import sys
from pathlib import Path

# Add SatelliteCloudGenerator path
# Assuming this module is importable from where this script is run, 
# or that appropriate sys.path modifications are made by the caller.
# Ideally, we should handle this more robustly, but for now we follow the pattern.
# Add SatelliteCloudGenerator path
# We rely on PYTHONPATH being set correctly (e.g. by SLURM script)
try:
    from src.CloudSimulator import add_cloud
except ImportError:
    print("Warning: Could not import CloudSimulator. Cloud augmentation will fail.")
    print("Ensure 'SatelliteCloudGenerator' is in your PYTHONPATH.")
    add_cloud = None



def augment_channel_swap_bgr(img):
    """
    Swap channels: RGB -> BGR (0,1,2 -> 2,1,0)
    Args:
        img: Numpy array [H, W, C] in range [0, 1] (float32)
    Returns:
        Augmented image as Numpy array
    """
    return img[:, :, [2, 1, 0]]

def augment_channel_swap_gbr(img):
    """
    Swap channels: RGB -> GBR (0,1,2 -> 1,2,0)
    Args:
        img: Numpy array [H, W, C] in range [0, 1] (float32)
    Returns:
        Augmented image as Numpy array
    """
    return img[:, :, [1, 2, 0]]

def augment_channel_swap_brg(img):
    """
    Swap channels: RGB -> BRG (0,1,2 -> 2,0,1)
    Args:
        img: Numpy array [H, W, C] in range [0, 1] (float32)
    Returns:
        Augmented image as Numpy array
    """
    return img[:, :, [2, 0, 1]]

def augment_cloud(img, seed=None):
    """
    Add synthetic clouds.
    Args:
        img: Numpy array [H, W, C] in range [0, 1] (float32) OR Tensor [1, C, H, W]
        seed: Optional int for deterministic clouds
    Returns:
        Augmented image as Tensor [1, C, H, W] in range [0, 1]
    """
    if add_cloud is None:
        raise ImportError("CloudSimulator not available")
        
    # Handle Input Type
    if isinstance(img, torch.Tensor):
        img_tensor = img.float()
        if img_tensor.ndim == 3:
            img_tensor = img_tensor.unsqueeze(0)
    else:
        # Assume Numpy [H, W, C]
        # Convert to tensor [C, H, W]
        img_tensor = torch.from_numpy(img.transpose(2, 0, 1)).float()
        # Add batch dim [1, C, H, W]
        img_tensor = img_tensor.unsqueeze(0)
    
    # Add cloud
    # Using default parameters for now
    cloudy_img = add_cloud(img_tensor, seed=seed)
    
    return cloudy_img

# Registry of augmentation functions
AUGMENTATIONS = {
    "channel_swap_bgr": augment_channel_swap_bgr,
    "channel_swap_gbr": augment_channel_swap_gbr,
    "channel_swap_brg": augment_channel_swap_brg,
    "cloud_overlay": augment_cloud,
    "none": lambda x: x # Identity
}
