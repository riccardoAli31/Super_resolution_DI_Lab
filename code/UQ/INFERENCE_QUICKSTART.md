# Inference Script Quickstart

This guide covers usage of `sampling_inference_cached.py` for performing super-resolution inference.

## Basic Usage

```bash
python sampling_inference_cached.py \
    --resshift_path /path/to/ResShift \
    --model_path /path/to/model.pth \
    --vqgan_path /path/to/vqgan.pth \
    --config_path /path/to/config.yaml \
    --hr_dir /path/to/ground_truth_images \
    --output_dir /path/to/output \
    --num_samples 10
```

## Key Arguments

### Output Organization
- `--group_output_by_type`: **(New)** If set, creates top-level directories for each file type (`sr/`, `hr/`, `latents/`) instead of per-image subdirectories.
    - **Default (flag unset):** `output_dir/image_id/sr/image_sample001.png`
    - **With flag:** `output_dir/sr/image_id_sample001.png`

### Augmentations
- `--augmentation`: Apply augmentations to input images before inference.
    - Options: 
        - `none`: Identity (No change).
        - `cloud_overlay`: Adds synthetic clouds.
        - `channel_swap_bgr`: Swaps RGB to BGR.
        - `channel_swap_gbr`: Swaps RGB to GBR.
        - `channel_swap_brg`: Swaps RGB to BRG.
    - Example: `--augmentation cloud_overlay`

### Sampling Control
- `--num_samples`: Number of SR samples to generate per input image.
- `--seed`: Base random seed.
    - **Note:** Deterministic seeding is enforced. The actual seed used for an image is `base_seed + Hash(image_name)`.
- `--scale_factor`: Super-resolution scale (default: 4).

### Performance/Debugging
- `--track_memory`: Log peak VRAM usage.
- `--save_latent`: Save the encoded latent representations (default: True).

## SLURM Scripts

Located in `slurm/`:
- `run_full_suite.slurm`: Main script for full-scale inference jobs.
    - **Automated Job Array:** Submits 5 parallel tasks (Array 0-4) covering all augmentation types (`none`, `cloud`, 4 swaps).
    - **Output:** Automatically creates directories like `NAIP_FINAL_random_20`, `NAIP_FINAL_random_20_cloud_overlay`, etc.
- `test_group_by_type.slurm`: Example script using the grouped output structure.

## Dependencies

The script relies on `SatelliteCloudGenerator` for cloud augmentations. This dependency is located at:
`/p/project1/hai_1121/new_folder/code/SatelliteCloudGenerator`
Ensure `PYTHONPATH` includes this directory (handled automatically in provided SLURM scripts).
