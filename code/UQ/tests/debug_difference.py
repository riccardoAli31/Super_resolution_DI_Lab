#!/usr/bin/env python
"""
Debug script to understand the numerical difference between cached and original sampler.

This script will:
1. Run both samplers with identical inputs
2. Save intermediate tensors at each step
3. Compare to find where divergence occurs
"""

import sys
import os
from pathlib import Path

RESSHIFT_PATH = "/p/project1/hai_1121/new_folder/code/ResShift/"
sys.path.insert(0, RESSHIFT_PATH)

import torch
from omegaconf import OmegaConf
from sampler import ResShiftSampler
from modules.cached_sampler import CachedResShiftSampler
from utils import util_image

# Configuration
MODEL_PATH = "/p/project1/hai_1121/new_folder/models/resshift_bilinear_f4_300000.pth"
VQGAN_PATH = "/p/project1/hai_1121/new_folder/models/autoencoder_bilinear_f4_321500.pth"
CONFIG_PATH = "/p/project1/hai_1121/new_folder/code/ResShift/configs/degrade_swinunet_128_f4.yaml"

TEST_IMAGE = "/p/project1/hai_1121/new_folder/data/NAIP_FINAL/train_lq/10026_m_4007309_sw_18_1_20170910_00000.png"
SEED = 12345


def setup_distributed():
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = '0'
        os.environ['RANK'] = '0'
        os.environ['WORLD_SIZE'] = '1'
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = '12358'
    
    import torch.distributed as dist
    if not dist.is_initialized():
        dist.init_process_group(
            backend='nccl' if torch.cuda.is_available() else 'gloo',
            init_method='env://',
            world_size=1,
            rank=0
        )


def main():
    print("="*80)
    print("DEBUGGING NUMERICAL DIFFERENCE")
    print("="*80)
    
    setup_distributed()
    
    # Load config
    configs = OmegaConf.load(CONFIG_PATH)
    configs.model.ckpt_path = str(MODEL_PATH)
    configs.autoencoder.ckpt_path = str(VQGAN_PATH)
    configs.diffusion.params.sf = 4
    
    print("\nLoading models...")
    orig_sampler = ResShiftSampler(
        configs, sf=4, chop_size=512, chop_stride=448,
        chop_bs=1, use_amp=True, seed=SEED,
        padding_offset=configs.model.params.get('lq_size', 64),
    )
    
    cached_sampler = CachedResShiftSampler(
        configs, sf=4, chop_size=512, chop_stride=448,
        chop_bs=1, use_amp=True, seed=SEED,
        padding_offset=configs.model.params.get('lq_size', 64),
    )
    
    print("✓ Models loaded\n")
    
    # Prepare input
    im_lq = util_image.imread(TEST_IMAGE, chn='rgb', dtype='float32')
    im_lq_tensor = util_image.img2tensor(im_lq).cuda()
    y0 = (im_lq_tensor - 0.5) / 0.5
    
    print(f"Input shape: {y0.shape}")
    print(f"Input range: [{y0.min():.4f}, {y0.max():.4f}]")
    print()
    
    # ============================================================
    # ORIGINAL SAMPLER
    # ============================================================
    print("="*80)
    print("ORIGINAL SAMPLER")
    print("="*80)
    
    orig_sampler.setup_seed(SEED)
    print(f"Seed set to: {SEED}")
    
    # Get initial RNG state
    rng_state_before = torch.get_rng_state()
    cuda_rng_state_before = torch.cuda.get_rng_state()
    
    with torch.cuda.amp.autocast():
        result_orig = orig_sampler.sample_func(y0, noise_repeat=False, mask=None)
    
    result_orig = result_orig * 0.5 + 0.5
    
    print(f"Output shape: {result_orig.shape}")
    print(f"Output range: [{result_orig.min():.4f}, {result_orig.max():.4f}]")
    print(f"Output mean: {result_orig.mean():.4f}")
    print()
    
    # ============================================================
    # CACHED SAMPLER
    # ============================================================
    print("="*80)
    print("CACHED SAMPLER")
    print("="*80)
    
    # Reset RNG to same state as original
    torch.set_rng_state(rng_state_before)
    torch.cuda.set_rng_state(cuda_rng_state_before)
    
    print(f"RNG state reset to match original")
    print(f"Base seed: {SEED}")
    
    # Encode (should not consume random numbers with VQModelTorch)
    print("\n[1] Encoding...")
    latent = cached_sampler.encode_image_to_latent(TEST_IMAGE)
    print(f"    Latent z_y shape: {latent['z_y'].shape}")
    print(f"    Latent z_y range: [{latent['z_y'].min():.4f}, {latent['z_y'].max():.4f}]")
    
    # Check if RNG state changed during encoding
    rng_state_after_encode = torch.get_rng_state()
    cuda_rng_state_after_encode = torch.cuda.get_rng_state()
    
    rng_changed = not torch.equal(rng_state_before, rng_state_after_encode)
    cuda_rng_changed = not torch.equal(cuda_rng_state_before, cuda_rng_state_after_encode)
    
    print(f"    CPU RNG changed during encoding: {rng_changed}")
    print(f"    CUDA RNG changed during encoding: {cuda_rng_changed}")
    
    if rng_changed or cuda_rng_changed:
        print("    ⚠️  WARNING: Encoding consumed random numbers!")
        print("    This explains why results differ from original.")
    
    # Sample (this will reset seed internally)
    print("\n[2] Sampling...")
    cached_sampler.seed = SEED
    results_cached, _ = cached_sampler.sample_from_latent(latent, num_samples=1, seed_offset=0)
    result_cached = results_cached[0]
    
    print(f"    Output shape: {result_cached.shape}")
    print(f"    Output range: [{result_cached.min():.4f}, {result_cached.max():.4f}]")
    print(f"    Output mean: {result_cached.mean():.4f}")
    print()
    
    # ============================================================
    # COMPARISON
    # ============================================================
    print("="*80)
    print("COMPARISON")
    print("="*80)
    
    diff = torch.abs(result_orig - result_cached)
    
    print(f"Absolute difference:")
    print(f"  Mean: {diff.mean():.6f}")
    print(f"  Max:  {diff.max():.6f}")
    print(f"  Min:  {diff.min():.6f}")
    print(f"  Std:  {diff.std():.6f}")
    
    # Show where max difference occurs
    max_idx = diff.argmax()
    max_coords = torch.unravel_index(max_idx, diff.shape)
    print(f"\nMax difference location: {max_coords}")
    print(f"  Original value: {result_orig.flatten()[max_idx]:.6f}")
    print(f"  Cached value:   {result_cached.flatten()[max_idx]:.6f}")
    
    # Histogram of differences
    print(f"\nDifference distribution:")
    bins = [0, 0.001, 0.01, 0.05, 0.1, 1.0]
    for i in range(len(bins)-1):
        count = ((diff >= bins[i]) & (diff < bins[i+1])).sum().item()
        pct = 100.0 * count / diff.numel()
        print(f"  [{bins[i]:.3f}, {bins[i+1]:.3f}): {count:8d} pixels ({pct:5.2f}%)")
    
    print("\n" + "="*80)
    print("CONCLUSION")
    print("="*80)
    
    if diff.mean() < 0.01 and diff.max() < 0.1:
        print("✅ Difference is small and acceptable for practical use.")
        print("   The cached sampler can be safely used for inference.")
    else:
        print("⚠️  Difference is larger than expected.")
        print("   Further investigation needed.")
    
    print("="*80)


if __name__ == "__main__":
    main()
