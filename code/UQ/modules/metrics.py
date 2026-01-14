import pandas as pd
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import opensr_test
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import os
import time
from PIL import Image
import lpips

class LPIPSWrapper:
    """
    Wrapper for LPIPS metric to ensure correct input scaling and output shape.
    """
    def __init__(self, net='alex', spatial=True, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.loss_fn = lpips.LPIPS(net=net, spatial=spatial).to(self.device)
        self.loss_fn.eval()

    def forward(self, input_tensor, target_tensor):
        """
        Compute LPIPS between input and target.
        
        Args:
            input_tensor: [B, C, H, W] in range [-1, 1]
            target_tensor: [B, C, H, W] in range [-1, 1]
            
        Returns:
            [B, 1, H, W] error map (if spatial=True)
        """
        # LPIPS expects inputs in [-1, 1]
        # We assume inputs are already in [-1, 1] as per ResShift convention
        
        with torch.no_grad():
            return self.loss_fn(input_tensor.to(self.device), target_tensor.to(self.device))


#Metrics (using compute() function )
# - reflectance     : Measures how the SR process affects the reflectance norm of the LR image.  Lower values indicate better reflectance consistency. 
# - spectral        : Measures how the SR process affects the spectral signature of the LR image, using the Spectral Angle Distance (SAD) by default. Lower values indicate better spectral consistency (angles in degrees). 
# - spatial         : Measures spatial alignment between the SR and LR images, e.g., via phase‑correlation of matching points. Lower values indicate better spatial consistency. 
# - synthesis       : Measures how much high‑frequency detail the SR model introduces relative to the LR reference. Higher values are better (i.e., more “detail” improvement). 
# - ha_metric       : “Hallucination” metric — the amount of high‑gradient detail in the SR image that is *not present* in the HR reference. Lower values indicate fewer hallucinations (better correctness).
# - om_metric       : “Omission” metric — the amount of detail present in the HR image but *not represented* in the SR image. Lower values indicate fewer omissions (better correctness). :
# - im_metric       : “Improvement” metric — the amount of detail in the SR image that is present in HR but not in LR. Higher values indicate the model added useful high‑frequency detail (better correctness). 
# - kl              : Kullback‑Leibler divergence between image distributions (used for distributional consistency) – lower is better.
# - l1              : L1 error (mean absolute error) between compared images.
# - l2              : L2 error (mean squared error) between compared images.
# - pbias           : Percent bias — the bias (over‑ or under‑prediction) of SR relative to HR or LR, expressed in percent.
# - psnr            : Peak Signal‑to‑Noise Ratio — a traditional image quality metric, higher values indicate better fidelity.
# - sad             : Spectral Angle Distance — angle between spectral vectors of SR and HR (or LR), lower is better (measured in degrees).

#Additional functions
# uncertainty_map()
# absolute_error_map()

#############################################
#                                           #
#               Example Code                #
#                                           #
#############################################
"""

INPUT_DIR_LR = Path('/p/project1/hai_1121/workspace_maxi/mydata_DLR/NAIP/LR')
INPUT_DIR_HR = Path('/p/project1/hai_1121/workspace_maxi/mydata_DLR/NAIP/HR')
INPUT_DIR_SR = Path('/p/project1/hai_1121/workspace_maxi/mydata_DLR/NAIP/SR/Inference_sampling')
OUTPUT_DIR_CSV = Path('/p/project1/hai_1121/workspace_maxi/mydata_DLR/NAIP/SR/Inference_sampling')

metrics_images = Metrics()

to_be_computed_metrics = {'reflectance','spectral','spatial','synthesis','ha_metric','om_metric','im_metric','kl','l1','l2','pbias','psnr','sad'} #all possible metrics

metrics_images.compute(INPUT_DIR_SR,INPUT_DIR_HR, INPUT_DIR_LR,metrics=to_be_computed_metrics)

print(metrics_images.get_metrics())

metrics_images.save_metrics(OUTPUT_DIR_CSV)
"""

"""
Tasks:  - add batch creater from folder
        - batch wise ??? -> speed up?
        - move to gpu???
        - ipsnr = psnr????
"""


class Metrics:
    def __init__(self,device=None):
        self.metrics_values = pd.DataFrame({})
        self.metrics_set = {'reflectance','spectral','spatial','synthesis','ha_metric','om_metric','im_metric','kl','l1','l2','pbias','psnr','sad','lpips'}
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize LPIPS wrapper
        self.lpips_wrapper = LPIPSWrapper(net='alex', spatial=True, device=self.device)

    def png_to_array(self,Image_DIR):
        return plt.imread(Image_DIR)

    def png_to_torch(self,image_path):
        """
        Load a PNG image from disk and convert it into a normalized PyTorch tensor.

        Args:
            image_path (str): Path to the PNG image file.

        Returns:
            torch.Tensor: Image tensor with shape [3, H, W].
                        Pixel values are normalized to the range [0, 1].

        """
        """
        image = plt.imread(image_path)  # shape: (H, W, C) or (H, W)

        # If image is float (0-1), keep it; if uint8 (0-255), convert to float
        if image.dtype == np.uint8:
            image = image.astype(np.float32) / 255.0

        # Convert to torch tensor and move channels first
        if image.ndim == 2:  # grayscale
            tensor_image = torch.from_numpy(image).unsqueeze(0)  # shape [1, H, W]
        else:
            tensor_image = torch.from_numpy(image).permute(2, 0, 1)  # shape [C, H, W]
        """
        transform = T.Compose([T.ToTensor()])  # Converts to [C, H, W] and normalizes to [0, 1]
    
        image = Image.open(image_path).convert('RGB')  # Ensure 3 channels (RGB)

        tensor_image = transform(image)  # shape [3, H, W]  

        # Check for 3 channels
        if tensor_image.shape[0] != 3:
            raise ValueError(f"Expected image with 3 channels (RGB), but got {tensor_image.shape[0]} channels: shape {tuple(tensor_image.shape)}")

        return tensor_image.to(self.device)  # <- move to GPU

    def compute_single(self, SR, HR, LR, metrics=None):
        available_metrics = self.metrics_set
        if metrics is None:
            metrics_to_compute = available_metrics
        else:
            metrics_to_compute = set(metrics)
            unknown = metrics_to_compute - available_metrics
            if unknown:
                raise ValueError(f"Unknown metrics specified: {unknown}. Available: {available_metrics}")
        

        # Compute metrics
        results = {}
        for key in (metrics_to_compute & {'kl','l1','l2','pbias','psnr','sad'}):
            results[key] = opensr_test.distance.get_distance(SR,HR,key,"image").item()     # scalar
        
        if 'lpips' in metrics_to_compute:
            # LPIPS expects [-1, 1]
            # Our tensors are [0, 1] from png_to_torch
            sr_norm = SR * 2.0 - 1.0
            hr_norm = HR * 2.0 - 1.0
            
            # Add batch dim if missing
            if sr_norm.ndim == 3: sr_norm = sr_norm.unsqueeze(0)
            if hr_norm.ndim == 3: hr_norm = hr_norm.unsqueeze(0)
            
            # Compute spatial map
            lpips_error_map = self.lpips_wrapper.forward(sr_norm, hr_norm)
            
            # Save scalar mean for CSV
            results['lpips'] = lpips_error_map.mean().item()
            
            # Return full error map for saving (will be removed before CSV logging)
            results['lpips_error_map'] = lpips_error_map.cpu()
        
        if 'error_map' in metrics_to_compute:
            self.error_map(SR,HR)
        
        if metrics_to_compute & {'reflectance','spectral','spatial','synthesis','ha_metric','om_metric','im_metric'}:
            # Compute opensr-test metrics
            config = opensr_test.Config(
                device=self.device,
            )
            opensr_metrics = opensr_test.Metrics(config)
            opensr_results = opensr_metrics.compute(lr=LR, hr=HR, sr=SR)

            # Filter opensr results to include only requested metrics (and merge)
            for key, value in opensr_results.items():
                if key.lower() in metrics_to_compute:  # match ignoring case
                    results[key.lower()] = value

        return results

    def compute(self,SR_DIR,HR_DIR,LR_DIR,metrics = None):
        SR_path = Path(SR_DIR)
        HR_path = Path(HR_DIR)
        LR_path = Path(LR_DIR)

        print("Using device:", self.device)

        start_time = time.time()

        # Case 1: SR_path is a single file
        if SR_path.is_file():
            # Check HR is a single image
            if not HR_path.is_file():
                raise ValueError(f"HR path must be a single image, got {HR_DIR}")
            if not LR_path.is_file():
                raise ValueError(f"LR path must be a single image, got {LR_DIR}")
            SR = self.png_to_torch(SR_path)
            HR = self.png_to_torch(HR_path)
            LR = self.png_to_torch(LR_path)


            metrics_result = self.compute_single(SR,HR,LR,metrics)
            
            # Store results in DataFrame
            row = {
                "name": SR_path.stem,
                **metrics_result
            }
            self.metrics_values = pd.concat(
                [self.metrics_values, pd.DataFrame([row])],
                ignore_index=True
            )

        # Case 2: SR_path is a folder of SR image files (no subfolders)
        elif SR_path.is_dir() and any(SR_path.glob("*.png")):
            # Check: HR is a single image
            if not HR_path.is_file():
                raise ValueError(f"HR path must be a single image, got {HR_DIR}")
            HR = self.png_to_torch(HR_path).to(self.device)
            if not LR_path.is_file():
                raise ValueError(f"LR path must be a single image, got {LR_DIR}")
            LR = self.png_to_torch(LR_path).to(self.device)
            
            for idx, img_path in enumerate(sorted(SR_path.glob("*.png")), start=1):
                SR = self.png_to_torch(img_path).to(self.device)
                metrics_result = self.compute_single(SR, HR,LR,metrics)

                row = {
                    "name": SR_path.stem,
                    "run": idx,
                    **metrics_result
                }
                self.metrics_values = pd.concat(
                    [self.metrics_values, pd.DataFrame([row])],
                    ignore_index=True
                )
               

        # Case 3: SR_path is a folder of subfolders of SR images
        elif SR_path.is_dir():
            # Loop through each subfolder inside SR_path
            for subfolder in sorted(SR_path.iterdir()):
                if subfolder.is_dir():  # Ensure it's a directory (not a stray file)
                    sub_name = subfolder.stem 
                    
                    # Expected matching HR image path
                    LR_image_path = LR_path / f"{sub_name}.png"
                    
                    # Check if the corresponding HR image exists
                    if not LR_image_path.exists():
                        print(f" No matching LR image found for {sub_name} in {LR_path}")
                        continue  # Skip if no match

                    # Expected matching HR image path
                    HR_image_path = HR_path / f"{sub_name}.png"
                    
                    # Check if the corresponding HR image exists
                    if not HR_image_path.exists():
                        print(f" No matching HR image found for {sub_name} in {HR_path}")
                        continue  # Skip if no match
                    
                    # Load HR image
                    HR = self.png_to_torch(HR_image_path).to(self.device)
                    LR = self.png_to_torch(LR_image_path).to(self.device)
                    SR_variations = []

                    # Loop through all SR .png files inside the subfolder
                    for idx, img_path in enumerate(sorted(subfolder.glob("*.png")), start=1):
                        SR = self.png_to_torch(img_path).to(self.device)
                        metrics_result = self.compute_single(SR, HR, LR, metrics)

                        # Add one row per SR image
                        row = {
                            "name": sub_name,
                            "run": idx,
                            **metrics_result
                        }

                        self.metrics_values = pd.concat(
                            [self.metrics_values, pd.DataFrame([row])],
                            ignore_index=True
                        )
                    
        else:
            raise ValueError(f"Invalid SR_path: {SR_path}")
        end_time = time.time()
        elapsed = end_time - start_time
        print(f"Elapsed time: {elapsed:.2f} seconds")


    def get_metrics(self):
        return self.metrics_values

    def save_metrics(self, output_path: str, file_format: str = 'csv'):
        """
        Save the metrics DataFrame to disk.

        Args:
            output_path (str): Path to save the file (without extension if CSV/Excel).
            file_format (str): Format to save ('csv', 'excel', 'parquet').
        """
        path = Path(output_path)
        file_format = file_format.lower()

        if file_format == 'csv':
            path = path.with_suffix('.csv')
            self.metrics_values.to_csv(path, index=False)
        elif file_format == 'excel':
            path = path.with_suffix('.xlsx')
            self.metrics_values.to_excel(path, index=False)
        elif file_format == 'parquet':
            path = path.with_suffix('.parquet')
            self.metrics_values.to_parquet(path, index=False)
        else:
            raise ValueError(f"Unsupported file format: {file_format}")

    def uncertainty_map(self,SR_DIR_path: str, output_path: str):
        """
        Create an uncertainty map from SR variations and save it as a grayscale PNG.

        Args:
            SR_variations (torch.Tensor): Tensor of shape [n_variations, C, H, W].
            output_path (str or Path): Path to save the output PNG file.
        """

        image_paths = [
            os.path.join(SR_DIR_path, f) 
            for f in os.listdir(SR_DIR_path) 
            if f.lower().endswith('.png')
        ]
        image_paths.sort()  # Optional: ensure consistent ordering

        # Load all images as tensors
        tensors = [self.png_to_torch(p) for p in image_paths]

        # Stack into a single tensor [N, C, H, W]
        SR_variations = torch.stack(tensors, dim=0)

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)  # ensure folder exists

        # Compute interval size: mean over variations, then over channels
        srs_stdev = SR_variations.std(dim=0)           # [C, H, W]
        interval_size = (srs_stdev * 2).mean(dim=0)   # [H, W]

        # Convert to numpy
        arr = interval_size.cpu().numpy()

        # Normalize to [0,1] for saving as grayscale
        arr_min, arr_max = arr.min(), arr.max()
        if arr_max > arr_min:
            arr_norm = (arr - arr_min) / (arr_max - arr_min)
        else:
            arr_norm = arr * 0

        # Save PNG
        plt.imsave(output_path, arr_norm, cmap='gray', vmin=0, vmax=1)

    def absolute_error_map(SR: torch.Tensor, HR: torch.Tensor, output_path: str):
        """
        Compute the absolute error map between SR and HR images and save as grayscale PNG.

        Args:
            SR (torch.Tensor): Super-resolved image, shape [C, H, W].
            HR (torch.Tensor): High-resolution reference image, shape [C, H, W].
            output_path (str or Path): Path to save the output PNG file.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if SR.shape != HR.shape:
            raise ValueError(f"Shape mismatch: SR {SR.shape}, HR {HR.shape}")

        # Compute absolute error and mean over channels
        abs_error = torch.abs(SR - HR).mean(dim=0)  # [H, W]

        # Convert to numpy
        arr = abs_error.cpu().numpy()

        # Normalize to [0,1] for saving
        arr_min, arr_max = arr.min(), arr.max()
        if arr_max > arr_min:
            arr_norm = (arr - arr_min) / (arr_max - arr_min)
        else:
            arr_norm = arr * 0  # flat if no error

        # Save PNG
        plt.imsave(output_path, arr_norm, cmap='gray', vmin=0, vmax=1)