"""
utils/sanity_check.py
=====================
Pre-training sanity checks to catch common configuration errors early.

Run with:
    python -m utils.sanity_check

Author: Research Team
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def check_dataset_paths(cfg) -> bool:
    """Verify all dataset directory paths exist."""
    ok = True
    for name, path in [
        ("images_root", cfg.paths.images_root),
        ("text_root",   cfg.paths.text_root),
        ("train_img_dir",  cfg.paths.train_img_dir),
        ("train_mask_dir", cfg.paths.train_mask_dir),
        ("val_img_dir",    cfg.paths.val_img_dir),
        ("val_mask_dir",   cfg.paths.val_mask_dir),
    ]:
        exists = os.path.isdir(path)
        status = "OK  " if exists else "FAIL"
        print(f"  [{status}] {name}: {path}")
        if not exists:
            ok = False
    return ok


def check_sample_loading(cfg) -> bool:
    """Try loading one image and one mask to verify format."""
    from dataset.preprocessing import load_mri_slice, load_mask_slice

    img_dir  = cfg.paths.train_img_dir
    mask_dir = cfg.paths.train_mask_dir

    img_files = [f for f in os.listdir(img_dir) if f.endswith(".npy")]
    if not img_files:
        print("  [FAIL] No .npy image files found in train dir")
        return False

    img_path  = os.path.join(img_dir,  img_files[0])
    mask_path = os.path.join(mask_dir, img_files[0])

    try:
        img  = load_mri_slice(img_path)    # (H, W, 3) uint8
        print(f"  [OK  ] Image: shape={img.shape}  dtype={img.dtype}  "
              f"min={img.min()}  max={img.max()}")
    except Exception as e:
        print(f"  [FAIL] Failed to load image: {e}")
        return False

    if os.path.isfile(mask_path):
        try:
            mask = load_mask_slice(mask_path)
            print(f"  [OK  ] Mask:  shape={mask.shape}  dtype={mask.dtype}  "
                  f"unique={np.unique(mask).tolist()}")
        except Exception as e:
            print(f"  [FAIL] Failed to load mask: {e}")
            return False
    else:
        print(f"  [WARN] Mask not found for {img_files[0]}")

    return True


def check_model_forward(cfg) -> bool:
    """Run a single forward pass through the baseline and multimodal models."""
    from models.baseline_unet import BaselineUNet
    from models.multimodal_unet import MultimodalUNet

    device = torch.device("cpu")
    B, C, H, W = 2, 3, 256, 256

    # -- Baseline --
    try:
        model = BaselineUNet(encoder_name="resnet34", encoder_weights=None)
        x     = torch.randn(B, C, H, W)
        out   = model(x)
        assert out.shape == (B, 1, H, W), f"Expected (B,1,H,W), got {out.shape}"
        print(f"  [OK  ] Baseline forward: input={tuple(x.shape)} -> output={tuple(out.shape)}")
    except Exception as e:
        print(f"  [FAIL] Baseline model failed: {e}")
        return False

    # -- Multimodal --
    try:
        model = MultimodalUNet(
            encoder_name="resnet34",
            encoder_weights=None,
            fusion_type="concat",
            freeze_clip=True,
        )
        import open_clip
        tokens = open_clip.tokenize(["brain lesion"] * B)   # (B, 77)
        out    = model(x, tokens)
        assert out.shape == (B, 1, H, W), f"Expected (B,1,H,W), got {out.shape}"
        print(f"  [OK  ] Multimodal forward: image={tuple(x.shape)} "
              f"+ text={tuple(tokens.shape)} -> output={tuple(out.shape)}")
    except Exception as e:
        print(f"  [FAIL] Multimodal model failed: {e}")
        return False

    return True


def check_loss(cfg) -> bool:
    """Verify loss functions work on random tensors."""
    from models.losses import CombinedLoss

    try:
        loss_fn = CombinedLoss()
        logits  = torch.randn(4, 1, 256, 256)
        targets = (torch.rand(4, 1, 256, 256) > 0.5).float()
        loss    = loss_fn(logits, targets)
        assert loss.item() > 0
        print(f"  [OK  ] CombinedLoss: {loss.item():.4f}")
    except Exception as e:
        print(f"  [FAIL] Loss check failed: {e}")
        return False

    return True


def run_all_checks():
    """Run all sanity checks and print a summary."""
    from configs.config import Config
    cfg = Config()

    print("\n" + "="*55)
    print("  SANITY CHECK: Text-Guided Brain Tumor Segmentation")
    print("="*55)

    results = {}

    print("\n[1] Dataset Paths")
    results["paths"] = check_dataset_paths(cfg)

    print("\n[2] Sample Loading")
    results["loading"] = check_sample_loading(cfg)

    print("\n[3] Model Forward Passes")
    results["models"] = check_model_forward(cfg)

    print("\n[4] Loss Functions")
    results["loss"] = check_loss(cfg)

    print("\n" + "="*55)
    all_ok = all(results.values())
    if all_ok:
        print("  All checks PASSED - ready to train!")
    else:
        failed = [k for k, v in results.items() if not v]
        print(f"  FAILED checks: {failed}")
    print("="*55 + "\n")

    return all_ok


if __name__ == "__main__":
    run_all_checks()
