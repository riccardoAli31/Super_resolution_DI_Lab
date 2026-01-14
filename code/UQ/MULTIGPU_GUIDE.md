# Multi-GPU Inference Guide

## Overview

The cached inference pipeline now automatically distributes images across all available GPUs for efficient batch processing.

## How It Works

1. **Automatic GPU Detection**: Script detects available GPUs
2. **Image Distribution**: Images are evenly split across GPUs
3. **Parallel Processing**: Each GPU processes its subset independently
4. **Result Aggregation**: All results are saved to the same output directory

## Usage

### Single GPU (default)
```bash
python sampling_inference_cached.py --input_dir /path/to/images
```

### Multi-GPU (4 GPUs)

**Method 1: SLURM batch job**
```bash
sbatch slurm/run_simple_multigpu.slurm
```

## Results CSV

Each GPU saves its results independently to avoid race conditions:
- GPU 0: `inference_results_gpu0.csv`
- GPU 1: `inference_results_gpu1.csv`
- GPU 2: `inference_results_gpu2.csv`
- GPU 3: `inference_results_gpu3.csv`

After the job completes, these are automatically merged into `inference_results.csv` by the SLURM script.

**Manual merge (if needed):**
```bash
cd /p/project1/hai_1121/workspace_timo/code/UQ
python merge_gpu_results.py /path/to/output_dir
```

## Checking GPU Usage

During job execution:
```bash
# On login node - check your running jobs
squeue -u $USER

# Check output logs
tail -f logs/inference_4gpu_*.out
```

You should see output like:
```
[GPU 0] Processing 250 images (indices 0-249)
[GPU 1] Processing 250 images (indices 250-499)
[GPU 2] Processing 250 images (indices 500-749)
[GPU 3] Processing 250 images (indices 750-999)
```

## Troubleshooting

### "Found 4 GPUs but not launched with distributed launcher"
- You're running in single-process mode
- Use `srun` with `--ntasks` matching GPU count to enable multi-GPU

### Only 1 GPU being used
- Verify SLURM allocation: `squeue -u $USER` should show `--gres=gpu:4`
- Check logs for "[GPU X]" messages indicating distribution

### GPUs have different speeds
- Normal - some images take longer than others
- Each GPU processes independently at its own pace

## Performance Tips

1. **More images = better efficiency**: Overhead is amortized over more images
2. **Balance samples vs images**: Process more images with fewer samples per image for better GPU distribution
3. **Monitor GPU memory**: Each GPU loads the model independently (~4GB per GPU)
4. **Use encode-only mode first**: Pre-compute latents, then run multiple sampling passes in parallel

## Advanced: Custom GPU Allocation

Edit the SLURM scripts to change GPU count:
```bash
#SBATCH --gres=gpu:2  # Use only 2 GPUs
#SBATCH --ntasks=2
```

The code automatically adapts to the number of available GPUs.
