# TODO List

## Inference Pipeline - Autoencoder Verification

- [ ] **Verify correct config file is used**
  - Check if `code/UQ/sampling_inference.py` uses the correct config
  - Current config path: `/p/project1/hai_1121/new_folder/code/ResShift/configs/degrade_swinunet_128_f4.yaml`
  - Confirm this matches the config used during model training
  
- [ ] **Verify autoencoder type**
  - Current config specifies: `ldm.models.autoencoder.VQModelTorch`
  - **If `VQModelTorch`**: Encoder is deterministic ✓ (optimization possible)
  - **If `AutoencoderKLTorch`**: Encoder is stochastic ✗ (need to check `sample_posterior` parameter)
  - Check if `autoencoder_bilinear_f4_321500.pth` matches the config specification

## Cached Inference Implementation ✅ COMPLETED

- [x] **Implemented `CachedResShiftSampler`** in `code/UQ/cached_sampler.py`
  - Extends `ResShiftSampler` with latent caching
  - Methods:
    - `encode_image_to_latent()`: Encode once (deterministic with VQModelTorch)
    - `save_latent()` / `load_latent()`: Persist latents to disk
    - `sample_from_latent()`: Run diffusion N times from cached latent
    - `inference_cached()`: Main pipeline with encode-once, sample-many
    - `batch_encode_directory()`: Batch preprocessing mode
  
- [x] **Created `sampling_inference_cached.py`**
  - New inference script using `CachedResShiftSampler`
  - Configurable modes:
    - `ENCODE_ONLY=True`: Only encode and save latents (preprocessing)
    - `ENCODE_ONLY=False`: Encode once, sample N times (efficient UQ)
  - Output structure: `OUTPUT_DIR/{image_name}/latents/` and samples

## Testing & Validation

- [ ] **Test cached inference**
  - Run on 1-2 test images first
  - Verify latents are saved correctly
  - Confirm output quality matches original `sampling_inference.py`
  - Compare timing: original vs cached (should be significantly faster)
  
- [ ] **Verify encoding determinism**
  - Encode same image twice
  - Compare latent tensors (should be identical)
  - This confirms VQModelTorch is deterministic
  
- [ ] **Production run**
  - Once validated, run on full dataset
  - Consider encode-only pass first, then sample later