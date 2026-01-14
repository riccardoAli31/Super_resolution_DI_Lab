#!/bin/bash
#SBATCH --account=hai_1121
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
#SBATCH --job-name=debug_swap
#SBATCH --output=/p/project1/hai_1121/workspace_timo/code/UQ/logs/%j_debug_swap.out
#SBATCH --error=/p/project1/hai_1121/workspace_timo/code/UQ/logs/%j_debug_swap.err

echo "Starting Debug Run"
source /p/project1/hai_1121/workspace_timo/Conda/bin/activate resshift_timo

export RESSHIFT_PATH="/p/project1/hai_1121/new_folder/code/ResShift/"
export MODEL_PATH="/p/project1/hai_1121/new_folder/models/resshift_bilinear_f4_300000.pth"
export VQGAN_PATH="/p/project1/hai_1121/new_folder/models/autoencoder_bilinear_f4_321500.pth"
export CONFIG_PATH="/p/project1/hai_1121/new_folder/code/ResShift/configs/degrade_swinunet_128_f4.yaml"

export PYTHONPATH=$PYTHONPATH:/p/project1/hai_1121/new_folder/code/SatelliteCloudGenerator
export PYTHONPATH=$PYTHONPATH:$RESSHIFT_PATH

cd /p/project1/hai_1121/workspace_timo/code/UQ

# Single image test
srun python sampling_inference_cached.py \
    --resshift_path "$RESSHIFT_PATH" \
    --model_path "$MODEL_PATH" \
    --vqgan_path "$VQGAN_PATH" \
    --config_path "$CONFIG_PATH" \
    --hr_dir "/p/project1/hai_1121/new_folder/data/NAIP_FINAL/train_gt" \
    --output_dir "debug_output_v3" \
    --num_samples 1 \
    --batch_size 1 \
    --max_images 1 \
    --selection_mode random \
    --seed 42 \
    --augmentation channel_swap_bgr \
    --group_output_by_type
