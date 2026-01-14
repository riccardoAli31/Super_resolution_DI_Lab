import rasterio 
import os
import numpy as np
from printing import print_metadata
from rasterio.plot import reshape_as_image
from PIL import Image
from rasterio.enums import Resampling
from utils import get_RGB_order_and_scale, load_tif

# def save_png(input_path:str, save_path:str = None, sensor: str = "RGB", verbose:bool = True):
#     with rasterio.open(input_path) as src:
#         if verbose:
#             print_metadata(src)

#         if save_path is None:
#             save_path = os.path.splitext(input_path)[0] + ".png" # save in same location as the tif file

#         data = src.read()

#         read_order, scale = get_RGB_order_and_scale(sensor)
        
#         data = data[read_order] * scale
#         if verbose:
#             print(f"Max: {data.max()}, Min: {data.min()}, Mean: {data.mean()}")
        
#         rgb = np.clip(data, 0, 255).astype(np.uint8)
#         rgb = reshape_as_image(rgb) # shape H,W,3
#         Image.fromarray(rgb).save(save_path)

def save_png(input_path:str, save_path:str = None, sensor: str = "RGB", verbose:bool = True):
    data = load_tif(input_path, verbose)
    if save_path is None:
        save_path = os.path.splitext(input_path)[0] + ".png" # save in same location as the tif file


    read_order, scale = get_RGB_order_and_scale(sensor)
    
    data = data[read_order] * scale
    if verbose:
        print(f"Max: {data.max()}, Min: {data.min()}, Mean: {data.mean()}")
    
    rgb = np.clip(data, 0, 255).astype(np.uint8)
    rgb = reshape_as_image(rgb) # shape H,W,3
    Image.fromarray(rgb).save(save_path)

# def save_npy(input_path:str, save_path:str = None, sensor: str = "RGB", verbose:bool = True):
#     with rasterio.open(input_path) as src:
#         if verbose:
#             print_metadata(src)

#         if save_path is None:
#             save_path = os.path.splitext(input_path)[0] + ".png" # save in same location as the tif file

#         data = src.read()
#         read_order, scale = get_RGB_order_and_scale(sensor)
        
#         data = data[read_order] * scale
#         data = np.nan_to_num(data, nan=0.0)
#         np.save(save_path, data)
#         if verbose:
#             print(f"Max: {data.max()}, Min: {data.min()}, Mean: {data.mean()}")
#     return data

def save_npy(input_path:str, save_path:str = None, sensor: str = "RGB", verbose:bool = True):
    data = load_tif(input_path, verbose)
    if save_path is None:
        save_path = os.path.splitext(input_path)[0] + ".png" # save in same location as the tif file
    read_order, scale = get_RGB_order_and_scale(sensor)
    
    data = data[read_order] * scale
    data = np.nan_to_num(data, nan=0.0)
    np.save(save_path, data)
    if verbose:
        print(f"Max: {data.max()}, Min: {data.min()}, Mean: {data.mean()}")
    return data

def downsample(input_path: str, save_path: str, target_resolution: float, verbose: bool = False):
    with rasterio.open(input_path) as src:
        if verbose:
            print_metadata(src)

        scale = target_resolution / src.res[0]
        new_height = int(src.height / scale)
        new_width = int(src.width / scale)

        data = src.read(
            out_shape = (src.count, new_height, new_width),
            resampling = Resampling.bilinear
        )

        transform = src.transform * src.transform.scale(
            (src.width / data.shape[-1]),
            (src.height / data.shape [-2])
        )
        meta = src.meta.copy()
        meta.update({
            "height": data.shape[1],
            "width": data.shape[2],
            "transform": transform,
            "compress": src.profile.get("compress", "lzw"),
            "driver": src.driver,
            "dtype": src.dtypes[0],
            "crs": src.crs
        })

        with rasterio.open(save_path, "w", **meta) as dst:
            dst.write(data)
            if verbose:
                print_metadata(dst)



