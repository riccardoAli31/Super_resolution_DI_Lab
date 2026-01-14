import rasterio 
from rasterio.windows import from_bounds
import numpy as np

def crop_to_extent_overlap(tif1, tif2, out1, out2):
    with rasterio.open(tif1) as src1, rasterio.open(tif2) as src2:
        if src1.crs != src2.crs:
            raise ValueError("CRS mismatch - rasters must be in the same projection!")

        bounds1, bounds2 = src1.bounds, src2.bounds
        intersection = (
            max(bounds1.left, bounds2.left),
            max(bounds1.bottom, bounds2.bottom),
            min(bounds1.right, bounds2.right),
            min(bounds1.top, bounds2.top),
        )

        if intersection[0] >= intersection[2] or intersection[1] >= intersection[3]:
            raise ValueError("No spatial overlap between rasters.")

        win1 = from_bounds(*intersection, transform=src1.transform)
        win2 = from_bounds(*intersection, transform=src2.transform)

        data1 = src1.read(window=win1)
        data2 = src2.read(window=win2)

        profile1 = src1.meta.copy()
        profile1.update({
            "height": win1.height,
            "width": win1.width,
            "transform": src1.window_transform(win1),
            "compress": src1.profile.get("compress"),  
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512
        })

        profile2 = src2.meta.copy()
        profile2.update({
            "height": win2.height,
            "width": win2.width,
            "transform": src2.window_transform(win2),
            "compress": src2.profile.get("compress"),  
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512
        })

        with rasterio.open(out1, "w", **profile1) as dst1:
            dst1.write(data1)
        with rasterio.open(out2, "w", **profile2) as dst2:
            dst2.write(data2)

    print(f"Saved bounding-box overlap: {out1}, {out2}")

def crop_to_valid_overlap(tif1, tif2, out1, out2):
    with rasterio.open(tif1) as src1, rasterio.open(tif2) as src2:
        if src1.crs != src2.crs or src1.transform != src2.transform:
            raise ValueError("CRS or transform mismatch — rasters must be aligned!")

        arr1 = src1.read(masked=True)  # masked array uses nodata automatically
        arr2 = src2.read(masked=True)

        # Step 1 — Build valid-data mask for both
        mask1 = ~arr1.mask.all(axis=0)  # valid if at least one band is not masked
        mask2 = ~arr2.mask.all(axis=0)

        # Step 2 — Combine masks
        overlap_mask = mask1 & mask2

        # Step 3 — Get bounding box of valid area
        rows, cols = np.where(overlap_mask)
        if len(rows) == 0:
            raise ValueError("No overlapping valid data found.")

        row_min, row_max = rows.min(), rows.max()
        col_min, col_max = cols.min(), cols.max()

        # Step 4 — Convert row/col to bounds
        top_left_x, top_left_y = src1.xy(row_min, col_min)
        bottom_right_x, bottom_right_y = src1.xy(row_max, col_max)
        bounds = (top_left_x, bottom_right_y, bottom_right_x, top_left_y)

        # Step 5 — Crop both rasters
        win1 = from_bounds(*bounds, src1.transform)
        win2 = from_bounds(*bounds, src2.transform)

        transform1 = src1.window_transform(win1)
        transform2 = src2.window_transform(win2)

        data1 = src1.read(window=win1)
        data2 = src2.read(window=win2)

        profile1 = src1.meta.copy()
        profile1.update({
            "height": win1.height,
            "width": win1.width,
            "transform": transform1,
            "compress": src1.profile.get("compress"),   # or "deflate", "jpeg" for Maxar-like
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512
        })
        profile2 = src2.meta.copy()
        profile2.update({
            "height": win2.height,
            "width": win2.width,
            "transform": transform2,
            "compress": src2.profile.get("compress"),   # or "deflate", "jpeg" for Maxar-like
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512
        })

        with rasterio.open(out1, "w", **profile1) as dst1:
            dst1.write(data1)
        with rasterio.open(out2, "w", **profile2) as dst2:
            dst2.write(data2)

    print(f"Saved fully valid overlap: {out1}, {out2}")