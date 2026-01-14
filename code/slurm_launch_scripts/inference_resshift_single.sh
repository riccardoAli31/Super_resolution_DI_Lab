#!/usr/bin/env bash

#SBATCH --account=hai_1095
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --threads-per-core=1
#SBATCH --time=00:05:00
#SBATCH --output=%j_demo.out
#SBATCH --error=%j_demo.out

source ~/.bashrc
jutil env activate -p hai_certify_ai4eo
conda activate resshift

CUDA_VISIBLE_DEVICES=0 python /p/project1/hai_1095/ResShift/inference_resshift.py  /p/project1/hai_1095/ResShift/configs/_inference_config.yaml &
wait