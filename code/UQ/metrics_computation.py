from pathlib import Path
import sys

# Add folder containing metrics.py to sys.path
sys.path.append("/p/project1/hai_1121/workspace_maxi/code/UQ/modules")

# Now import the module
from metrics import Metrics


#Configuration 
INPUT_DIR_LR = Path('/p/project1/hai_1121/workspace_riccardo/TUM_DI_Lab_DLR/code/some_tif_tools/output_pipeline/LR_noise')
INPUT_DIR_HR = Path('/p/project1/hai_1121/new_folder/data/NAIP/test_gt/')
INPUT_DIR_SR = Path('/p/project1/hai_1121/workspace_riccardo/TUM_DI_Lab_DLR/code/some_tif_tools/output_pipeline/SR_noise')
OUTPUT_DIR_CSV = Path('/p/project1/hai_1121/workspace_maxi/mydata_DLR/NAIP/UQ')

metrics_images = Metrics()

to_be_computed_metrics = {'reflectance','spectral','spatial','synthesis','ha_metric','om_metric','im_metric','kl','l1','l2','pbias','ipsnr','sad'} #all possible metrics

metrics_images.compute(INPUT_DIR_SR,INPUT_DIR_HR, INPUT_DIR_LR,metrics=to_be_computed_metrics)

print(metrics_images.get_metrics())

metrics_images.save_metrics(OUTPUT_DIR_CSV)