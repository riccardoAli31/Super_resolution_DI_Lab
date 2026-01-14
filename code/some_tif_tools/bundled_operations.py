from saving import save_png, downsample
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from utils import crawl_for_files
import os

def save_png_all(source_folder_path: str, destination_folder_path: str = None, parallel: bool = True, verbose: bool = False, sensor: str = "RGB", max_workers: int = 16):
    tif_paths = crawl_for_files(source_folder_path, ".tif")
    if not parallel:
        for tif_path in tqdm(tif_paths):
            save_png(tif_path, save_path, sensor, verbose)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            for tif_path in tif_paths:
                if destination_folder_path is None:
                    save_path = None
                else:
                    file_name = os.path.splitext(os.path.basename(tif_path))[0]
                    save_path = destination_folder_path + "/" + file_name + ".png"
                    futures[executor.submit(save_png, tif_path, save_path, sensor, verbose)] = tif_path

            for future in tqdm(as_completed(futures), total = len(futures)):
                tif_path = futures[future]
                try:
                    future.result()
                except Exception as e:
                    print(f"Error processing {tif_path}: {e}")


def downsample_all(source_folder_path: str, destination_folder_path: str, target_resolution: float, parallel: bool = True, verbose: bool = False, max_workers: int = 16):
    os.makedirs(destination_folder_path, exist_ok=True)
    tif_paths = crawl_for_files(source_folder_path, ".tif")
    if not parallel:
        for tif_path in tqdm(tif_paths):
                if verbose:
                    print(f"Downsampling to resolution {target_resolution} meters / pixel: {tif_path} -> {save_path}")

                downsample(tif_path, save_path, target_resolution, verbose=verbose)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            for tif_path in tif_paths:
                filename = os.path.basename(tif_path)
                save_path = os.path.join(destination_folder_path, filename)
                futures[executor.submit(downsample, tif_path, save_path, target_resolution, verbose)] = tif_path

            for future in tqdm(as_completed(futures), total=len(futures)):
                tif_path = futures[future]
                try:
                    future.result()
                except Exception as e:
                    print(f"Error processing {tif_path}: {e}")

if __name__ == "__main__":
    source_folder_path = "/p/scratch/hai_1095/NAIP_FINAL/original_tifs"
    destination_folder_path = "/p/scratch/hai_1095/NAIP_FINAL/tifs_at_10m"
    target_resolution = 10.0
    downsample_all(source_folder_path, destination_folder_path, target_resolution, True, verbose=False)


    # source_folder_path = "/p/scratch/hai_1095/NAIP_VILLAGES/tifs_at_10m"
    # destination_folder_path = "/p/scratch/hai_1095/NAIP_VILLAGES/pngs_at_10m"
    # sensor = "RGB"
    # save_png_all(source_folder_path,destination_folder_path=destination_folder_path, parallel=True, verbose=False, sensor=sensor)