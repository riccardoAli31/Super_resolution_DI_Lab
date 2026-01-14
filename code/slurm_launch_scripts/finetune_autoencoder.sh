#!/usr/bin/env bash

#SBATCH --account=hai_1095
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --time=24:00:00
#SBATCH --output=%j.out
#SBATCH --error=%j.out

source ~/.bashrc
jutil env activate -p hai_certify_ai4eo
conda activate resshift

SCRIPT=/p/project1/hai_1095/ResShift/main.py
DESTDIR=/p/project1/hai_1095/slurm_scripts_archive/${SLURM_JOB_ID}_autoencoder_bilinear

# Pass all script-specific arguments here
ARGS=(
  --cfg_path /p/project1/hai_1095/ResShift/configs/train_decoder_128_f4.yaml
  --save_dir /p/project1/hai_1095/____train_decode_bilinear
  --resume /p/project1/hai_1095/____train_decode_bilinear/2025-10-01-09-37/ckpts/model_311000.pth
)

# Use the DDP template
source /p/project1/hai_1095/slurm_launch_scripts/templates/DDP_SLURM_framework.sh "${ARGS[@]}"


