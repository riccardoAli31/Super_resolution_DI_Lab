#!/usr/bin/env bash

#SBATCH --account=hai_1121
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/p/project1/hai_1121/workspace_timo/code/latent_analysis/logs/prepare_mahalanobis_stats_%j.out
#SBATCH --error=/p/project1/hai_1121/workspace_timo/code/latent_analysis/logs/prepare_mahalanobis_stats_%j.err

# Activate environment
source /p/project1/hai_1121/workspace_timo/Conda/bin/activate resshift_timo

echo "Starting Mahalanobis Stats Preparation..."
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"

cd /p/project1/hai_1121/workspace_timo/code/latent_analysis
python prepare_density_stats.py

echo "Preparation complete."
