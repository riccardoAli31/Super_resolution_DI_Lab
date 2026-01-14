#!/usr/bin/env python
"""
Quick test script for cached sampler functionality.

Tests:
1. Single image encoding
2. Latent save/load
3. Multiple sampling from cached latent
4. Determinism verification
"""

import sys
import os
from pathlib import Path

# Setup paths
RESSHIFT_PATH = "/p/project1/hai_1121/new_folder/code/ResShift/"
sys.path.insert(0, RESSHIFT_PATH)

from omegaconf import OmegaConf
from modules.cached_sampler import CachedResShiftSampler

# Configuration
MODEL_PATH = "/p/project1/hai_1121/new_folder/models/resshift_bilinear_f4_300000.pth"
VQGAN_PATH = "/p/project1/hai_1121/new_folder/models/autoencoder_bilinear_f4_321500.pth"
CONFIG_PATH = "/p/project1/hai_1121/new_folder/code/ResShift/configs/degrade_swinunet_128_f4.yaml"

# Test image and output (can be overridden by command-line args)
TEST_IMAGE = None  # Will be set by command-line args or auto-detected
TEST_OUTPUT = "/p/project1/hai_1121/workspace_timo/code/UQ/test_outputs"


def setup_distributed():
    """Initialize distributed training for single GPU"""
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = '0'
        os.environ['RANK'] = '0'
        os.environ['WORLD_SIZE'] = '1'
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = '12355'
    
    import torch.distributed as dist
    import torch
    if not dist.is_initialized():
        dist.init_process_group(
            backend='nccl' if torch.cuda.is_available() else 'gloo',
            init_method='env://',
            world_size=1,
            rank=0
        )


def test_encoding(sampler, test_image):
    """Test 1: Encoding to latent"""
    print("\n" + "="*60)
    print("TEST 1: Encoding to latent")
    print("="*60)
    
    latent_dict = sampler.encode_image_to_latent(test_image)
    
    print(f"✓ Encoded image: {test_image}")
    print(f"  Latent shape: {latent_dict['z_y'].shape}")
    print(f"  Input shape: {latent_dict['y0'].shape}")
    print(f"  Padding applied: {latent_dict['padding_info']['flag_pad']}")
    
    return latent_dict


def test_save_load(sampler, latent_dict, output_dir):
    """Test 2: Save and load latent"""
    print("\n" + "="*60)
    print("TEST 2: Save and load latent")
    print("="*60)
    
    save_path = Path(output_dir) / "test_latent.pt"
    
    # Save
    sampler.save_latent(latent_dict, save_path)
    print(f"✓ Saved latent to: {save_path}")
    
    # Load
    loaded_dict = sampler.load_latent(save_path)
    print(f"✓ Loaded latent from: {save_path}")
    
    # Verify
    import torch
    diff = torch.abs(latent_dict['z_y'] - loaded_dict['z_y']).max().item()
    print(f"  Max difference: {diff:.2e} (should be ~0)")
    
    return loaded_dict


def test_sampling(sampler, latent_dict, output_dir, num_samples=3):
    """Test 3: Multiple sampling from cached latent"""
    print("\n" + "="*60)
    print(f"TEST 3: Multiple sampling (n={num_samples})")
    print("="*60)
    
    sr_images, seeds_used = sampler.sample_from_latent(latent_dict, num_samples=num_samples, seed_offset=0)
    
    print(f"✓ Generated {len(sr_images)} samples")
    for idx, (img, seed) in enumerate(zip(sr_images, seeds_used), 1):
        print(f"  Sample {idx}: shape {img.shape}, range [{img.min():.3f}, {img.max():.3f}], seed={seed}")
    
    return sr_images


def test_determinism(sampler, test_image):
    """Test 4: Verify encoding is deterministic"""
    print("\n" + "="*60)
    print("TEST 4: Determinism verification")
    print("="*60)
    
    # Encode twice
    latent1 = sampler.encode_image_to_latent(test_image)
    latent2 = sampler.encode_image_to_latent(test_image)
    
    import torch
    diff = torch.abs(latent1['z_y'] - latent2['z_y']).max().item()
    
    print(f"Encoded same image twice:")
    print(f"  Max difference: {diff:.2e}")
    
    if diff < 1e-6:
        print("  ✓ PASS: Encoding is deterministic!")
    else:
        print("  ✗ FAIL: Encoding is NOT deterministic!")
    
    return diff < 1e-6


def test_full_pipeline(sampler, test_image, output_dir):
    """Test 5: Full inference_cached pipeline"""
    print("\n" + "="*60)
    print("TEST 5: Full inference_cached pipeline")
    print("="*60)
    
    pipeline_output = Path(output_dir) / "pipeline_test"
    
    latent_path, seeds_used = sampler.inference_cached(
        image_path=test_image,
        output_dir=pipeline_output,
        num_samples=3,
        encode_only=False,
        save_latent=True,
        seed_offset=0
    )
    
    # Check outputs
    samples = list(pipeline_output.glob("*.png"))
    latents = list((pipeline_output / "latents").glob("*.pt"))
    
    print(f"✓ Pipeline complete")
    print(f"  Generated samples: {len(samples)}")
    print(f"  Saved latents: {len(latents)}")
    
    return len(samples) > 0 and len(latents) > 0


def main(test_image=None, output_dir=None):
    # Use provided parameters or fall back to globals
    test_img = test_image if test_image else TEST_IMAGE
    out_dir = output_dir if output_dir else TEST_OUTPUT
    
    print("\n" + "="*60)
    print("CACHED SAMPLER TEST SUITE")
    print("="*60)
    
    # Check test image exists
    if not Path(test_img).exists():
        print(f"\n✗ ERROR: Test image not found: {test_img}")
        print("Please update TEST_IMAGE path in the script")
        return
    
    # Setup
    setup_distributed()
    
    # Load config
    configs = OmegaConf.load(CONFIG_PATH)
    configs.model.ckpt_path = str(MODEL_PATH)
    configs.autoencoder.ckpt_path = str(VQGAN_PATH)
    configs.diffusion.params.sf = 4
    
    print(f"\nLoading model...")
    print(f"  Config: {CONFIG_PATH}")
    print(f"  Autoencoder: {configs.autoencoder.target}")
    
    # Create sampler
    sampler = CachedResShiftSampler(
        configs,
        sf=4,
        chop_size=512,
        chop_stride=448,
        chop_bs=1,
        use_amp=True,
        seed=12345,
        padding_offset=configs.model.params.get('lq_size', 64),
    )
    
    print("✓ Model loaded\n")
    
    # Create output directory
    output_path = Path(out_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Run tests
    results = {}
    
    try:
        latent_dict = test_encoding(sampler, test_img)
        results['encoding'] = True
        
        loaded_dict = test_save_load(sampler, latent_dict, output_path)
        results['save_load'] = True
        
        sr_images = test_sampling(sampler, latent_dict, output_path, num_samples=3)
        results['sampling'] = True
        
        results['determinism'] = test_determinism(sampler, test_img)
        
        results['pipeline'] = test_full_pipeline(sampler, test_img, output_path)
        
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    for test_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {test_name}")
    
    all_passed = all(results.values())
    print()
    if all_passed:
        print("🎉 All tests passed! The cached sampler is ready to use.")
    else:
        print("⚠️  Some tests failed. Please review the errors above.")
    
    print(f"\nTest outputs saved to: {output_path}")
    print("="*60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test CachedResShiftSampler")
    parser.add_argument("--test_image", type=str, default=None, help="Path to test image")
    parser.add_argument("--output_dir", type=str, default=TEST_OUTPUT, help="Output directory")
    args = parser.parse_args()
    
    # Determine test image
    if args.test_image:
        test_img = args.test_image
    else:
        import glob
        candidates = glob.glob("/p/project1/hai_1121/new_folder/data/NAIP_FINAL/train_lq/*.png")
        if candidates:
            test_img = candidates[0]
        else:
            print("ERROR: No test image found. Please specify --test_image")
            exit(1)
    
    # Call main with parameters
    main(test_image=test_img, output_dir=args.output_dir)
