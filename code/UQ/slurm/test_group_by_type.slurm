#!/bin/bash
#SBATCH --account=hai_1121
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --job-name=full_suite_verification
#SBATCH --output=/p/project1/hai_1121/workspace_timo/code/UQ/logs/%j_full_suite.out
#SBATCH --error=/p/project1/hai_1121/workspace_timo/code/UQ/logs/%j_full_suite.err

echo "=========================================="
echo "Full Suite Verification Run (Refactored)"
echo "=========================================="
echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "GPUs: $CUDA_VISIBLE_DEVICES"
echo "=========================================="

# Activate environment
source /p/project1/hai_1121/workspace_timo/Conda/bin/activate resshift_timo

# Define Paths (Centralized Configuration)
export RESSHIFT_PATH="/p/project1/hai_1121/new_folder/code/ResShift/"
export MODEL_PATH="/p/project1/hai_1121/new_folder/models/resshift_bilinear_f4_300000.pth"
export VQGAN_PATH="/p/project1/hai_1121/new_folder/models/autoencoder_bilinear_f4_321500.pth"
export CONFIG_PATH="/p/project1/hai_1121/new_folder/code/ResShift/configs/degrade_swinunet_128_f4.yaml"

# Ensure Python Path for modules
export PYTHONPATH=$PYTHONPATH:/p/project1/hai_1121/new_folder/code/SatelliteCloudGenerator
export PYTHONPATH=$PYTHONPATH:$RESSHIFT_PATH

# Configuration
HR_DIR="/p/project1/hai_1121/new_folder/data/NAIP_FINAL/train_gt" # We use HR to drive the process per plan
OUTPUT_DIR="/p/project1/hai_1121/new_folder/inference/test_color_fix_v2"

# Verification Settings
NUM_SAMPLES=2         # High number for robust UQ
MAX_IMAGES=2          # Per user request (enough for 4 GPUs)
BATCH_SIZE=2         # 20 samples fits in memory? If not, script handles splitting.
SEED=42

# Ensure proper work directory
cd /p/project1/hai_1121/workspace_timo/code/UQ

# Backup this script to output directory
mkdir -p "$OUTPUT_DIR"
cp "$0" "$OUTPUT_DIR/run_script_backup.slurm"
echo "Backed up SLURM script to $OUTPUT_DIR/run_script_backup.slurm"

# Run with srun
# Passing all arguments explicitly to python script
srun --ntasks=4 --ntasks-per-node=4 --gres=gpu:4 \
    python sampling_inference_cached.py \
    --resshift_path "$RESSHIFT_PATH" \
    --model_path "$MODEL_PATH" \
    --vqgan_path "$VQGAN_PATH" \
    --config_path "$CONFIG_PATH" \
    --hr_dir "$HR_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --num_samples $NUM_SAMPLES \
    --batch_size $BATCH_SIZE \
    --max_images $MAX_IMAGES \
    --selection_mode random \
    --seed $SEED \
    --augmentation cloud_overlay \
    --track_memory \
    --group_output_by_type

# Wait for all tasks to complete
wait

# Merge GPU results
echo ""
echo "Merging GPU results..."
if [ -f "merge_gpu_results.py" ]; then
    python merge_gpu_results.py "$OUTPUT_DIR"
else
    echo "merge_gpu_results.py not found, skipping merge."
fi

echo "Job completed: $(date)"
