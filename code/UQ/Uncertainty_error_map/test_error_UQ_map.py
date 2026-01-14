from pathlib import Path
import sys

# Add folder containing metrics.py to sys.path
sys.path.append("/p/project1/hai_1121/workspace_maxi/code/UQ/modules")

# Now import the module
from metrics import Metrics

metrics_images = Metrics()

SR_DIR_path = '/p/project1/hai_1121/workspace_timo/cached_inference_outputs/15043'
output_path='/p/project1/hai_1121/workspace_maxi/code/UQ/Uncertainty_error_map/1504_uncertainty_map.png'

metrics_images.uncertainty_map(SR_DIR_path, output_path)