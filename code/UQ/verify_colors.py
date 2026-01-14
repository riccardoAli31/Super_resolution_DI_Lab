import cv2
import numpy as np
import sys
from pathlib import Path

def get_avg_color(path):
    img = cv2.imread(str(path)) # Reads as BGR
    if img is None:
        return None
    return np.mean(img, axis=(0,1))

source_dir = Path("/p/project1/hai_1121/new_folder/data/NAIP_FINAL/train_gt")
dir_none = Path("/p/project1/hai_1121/new_folder/inference/NAIP_FINAL_random_20/hr")
dir_bgr = Path("/p/project1/hai_1121/new_folder/inference/NAIP_FINAL_random_20_channel_swap_bgr/hr")

files = [
    "23233_m_3707720_sw_18_1_20160718_00000.png"
]

print(f"{'File':<55} | {'None (BGR)':<20} | {'SwapBGR (BGR)':<20} | {'Diff (None-Swap)':<20}")
print("-" * 140)

for f in files:
    path_none = dir_none / f
    # BGR file has suffix
    f_bgr = f.replace(".png", "_channel_swap_bgr.png")
    path_bgr = dir_bgr / f_bgr
    
    c_none = get_avg_color(path_none)
    c_bgr = get_avg_color(path_bgr)
    
    if c_none is not None and c_bgr is not None:
        diff = np.abs(c_none - c_bgr)
        print(f"{f:<55} | {str(np.round(c_none, 1)):<20} | {str(np.round(c_bgr, 1)):<20} | {str(np.round(diff, 1)):<20}")
        if np.sum(diff) < 1.0:
            print("ALERT: IMAGES ARE IDENTICAL")
    else:
        print(f"Error reading files: {path_none} or {path_bgr}")
