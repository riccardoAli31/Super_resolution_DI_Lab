#!/bin/bash
#SBATCH --account=hai_1121
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --job-name=create_aug_latents
#SBATCH --output=/p/project1/hai_1121/workspace_timo/code/latent_analysis/logs/create_aug_latents_%j.out
#SBATCH --error=/p/project1/hai_1121/workspace_timo/code/latent_analysis/logs/create_aug_latents_%j.err

# Load environment
source ~/.bashrc
conda activate resshift_timo

# Set python path
export PYTHONPATH=$PYTHONPATH:/p/project1/hai_1121/workspace_timo/code/UQ
export PYTHONPATH=$PYTHONPATH:/p/project1/hai_1121/new_folder/code/ResShift

# Run script
cd /p/project1/hai_1121/workspace_timo/code/latent_analysis
python create_augmented_latents.py
