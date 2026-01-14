# ResShift Training Details

**Model Path:**
`/p/project1/hai_1121/new_folder/models/resshift_bilinear_f4_300000.pth`

**Training Configuration:**
`/p/project1/hai_1121/new_folder/code/ResShift/configs/degrade_swinunet_128_f4.yaml`

**Training Data:**
- **Source (Ground Truth):** `/p/scratch/hai_1095/NAIP_FINAL/train_gt`
- **Degradation:** On-the-fly simulation of Sentinel-2 degradation (haze, blur, noise, compression) applied to the ground truth images.

**Training Script:**
`/p/project1/hai_1121/new_folder/code/slurm_launch_scripts/train_resshift_4_GPUs_bilinear.sh`
