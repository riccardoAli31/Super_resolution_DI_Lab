#!/bin/bash
#SBATCH --account=hai_1121
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --job-name=compute_variance
#SBATCH --output=/p/project1/hai_1121/workspace_timo/code/latent_analysis/logs/%j_variance.out
#SBATCH --error=/p/project1/hai_1121/workspace_timo/code/latent_analysis/logs/%j_variance.err

# Activate environment
source /p/project1/hai_1121/workspace_timo/Conda/bin/activate resshift_timo

echo "Starting distributed variance computation..."
echo "Job ID: $SLURM_JOB_ID"

# Ensure log directory exists
mkdir -p /p/project1/hai_1121/workspace_timo/code/latent_analysis/logs

# Run 4 parallel processes, each handling a shard
# SLURM_PROCID will be 0, 1, 2, 3 for the 4 tasks
srun python /p/project1/hai_1121/workspace_timo/code/latent_analysis/compute_variance_metric.py --shard_id $SLURM_PROCID --num_shards 4

echo "All shards completed."

# Merge results (on head node / task 0 or just sequentially after wait)
# We can run this as a single task
echo "Merging results..."
python /p/project1/hai_1121/workspace_timo/code/latent_analysis/merge_variance_results.py

echo "Done."
