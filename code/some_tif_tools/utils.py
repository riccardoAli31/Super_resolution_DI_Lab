import os
from typing import List
import rasterio
from printing import print_metadata

def crawl_for_files(root_folder: str, extension: str):
        if not extension.startswith('.'):
            extension = '.' + extension

        paths = []
        for dirpath, _, filenames in os.walk(root_folder):
            for filename in filenames:
                if filename.lower().endswith(extension):
                    path = os.path.join(dirpath, filename)
                    paths.append(path)

        return paths

def recreate_with_new_extension(paths: List[str], new_ext: str):
    if not new_ext.startswith('.'):
        new_ext = '.' + new_ext

    return [os.path.splitext(p)[0] + new_ext for p in paths]

def load_tif(input_path:str, verbose: bool = True):
    with rasterio.open(input_path) as src:
        if verbose:
            print_metadata(src)
        data = src.read()
    return data

def get_RGB_order_and_scale(sensor: str):
    if sensor == "RGB":
        read_order = [0,1,2]
        scale = 1.0
    elif sensor == "BGR":
        read_order = [2, 1, 0]
        scale = 1.0
    elif sensor == "MAXAR_MS":
        read_order = [4,2,1,6]
        scale = 255.0 / 10_000
    elif sensor == "Sentinel2":
        read_order = [2,1,0,3]
        scale = 255.0 / 10_000
    else:
        raise ValueError("Unknown sensor. Please add.")
    
    return read_order, scale

if __name__ == "__main__":
    input_path = "/p/scratch/hai_1095/data_Codrut/roi_0/m_4007317_nw_18_060_20211105-m_4007317_sw_18_060_20211105-m_4007424_ne_18_060_20211105-m_4007424_se_18_060_20211105.tif"
    # input_path = "/p/scratch/hai_1095/MAXAR/MAXAR_Wildfire/10400100A1028F00-visual.tif"
    # input_path = "/p/scratch/hai_certify_ai4eo/MAXAR/NepalFloods2024/2022-03-26/031331122122.tif"
    load_tif(input_path)

