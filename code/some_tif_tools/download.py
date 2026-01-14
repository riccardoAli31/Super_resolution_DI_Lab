import pystac_client
from pathlib import Path
import requests
import os

def download_naip_for_location(lon: float, lat: float, output_dir: Path, location_id: str) -> dict:
    """
    Download NAIP imagery for a given location.
    Returns metadata about the download.
    """
    try:
        # Connect to STAC Catalog
        catalog = pystac_client.Client.open(
            "https://planetarycomputer.microsoft.com/api/stac/v1"
        )
        
        # Search for NAIP imagery
        search = catalog.search(
            collections=["naip"],
            intersects={"type": "Point", "coordinates": [lon, lat]},
            query={"gsd": {"eq": 1}},  # 1 meter resolution
            sortby=[{"field": "properties.datetime", "direction": "desc"}],
            max_items=1,
        )
        
        item_collection = search.item_collection()
        if len(item_collection) == 0:
            return {
                "status": "not_found",
                "location_id": location_id,
                "error": "No NAIP imagery at 1m resolution",
                "lon": lon,
                "lat": lat
            }
        
        item = item_collection[0]
        asset_href = item.assets["image"].href
        
        # Create filename with location ID prefix
        file_name = os.path.basename(asset_href)
        file_path = output_dir / file_name
        
        # Download the file
        response = requests.get(asset_href, stream=True, timeout=60)
        response.raise_for_status()
        
        with open(file_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        return {
            "status": "success",
            "location_id": location_id,
            "scene_id": item.id,
            "acquired": str(item.datetime),
            "file_name": file_name,
            "lon": lon,
            "lat": lat
        }
        
    except Exception as e:
        return {
            "status": "error",
            "location_id": location_id,
            "error": str(e),
            "lon": lon,
            "lat": lat
        }



#TODO Sentinel2 via STAC