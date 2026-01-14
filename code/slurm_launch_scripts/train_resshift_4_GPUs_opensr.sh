#!/usr/bin/env bash

#SBATCH --account=hai_1095
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --threads-per-core=1
#SBATCH --time=24:00:00
#SBATCH --output=%j_resshift.out
#SBATCH --error=%j_resshift.out

source ~/.bashrc
jutil env activate -p hai_certify_ai4eo
conda activate resshift

SCRIPT=/p/project1/hai_1095/ResShift/main.py
DESTDIR=/p/project1/hai_1095/slurm_scripts_archive/${SLURM_JOB_ID}_opensr

# Pass all script-specific arguments here
ARGS=(
  --cfg_path /p/project1/hai_1095/ResShift/configs/opensr_sentinel2_swinunet_128_f4.yaml 
  --save_dir /p/project1/hai_1095/__opensr-degradation-model 
  --resume /p/project1/hai_1095/__opensr-degradation-model/ckpts/model_224000.pth
)

# Use the DDP template
source /p/project1/hai_1095/slurm_launch_scripts/templates/DDP_SLURM_framework.sh "${ARGS[@]}"