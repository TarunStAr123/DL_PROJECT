"""
dataset/preprocessing.py
=========================
MRI and text preprocessing pipelines for BraTS 2020 FLAIR data.

ACTUAL DATA FORMAT (confirmed by inspection):
  Images : image_N.npy  -> (128, 128, 128)     float64  range [0, 1]
  Masks  : mask_N.npy   -> (128, 128, 128, 4)  float32  binary {0, 1}
  Text   : BraTS20_Training_{N+1}_flair_text.npy  -> (1, 128, 768) float32
           Pre-computed CLIP text embeddings (no CLIP download needed!)
  Mapping: image_N.npy <-> BraTS20_Training_{N+1} (0-indexed)

Pipeline:
  1. Build sample manifest: one record per (image_N, slice_idx) pair
  2. Load MRI slice: extract 2D slice from 3D volume -> (H, W, 3) uint8
  3. Load mask slice: collapse 4-channel -> binary (H, W) uint8
  4. Load text embedding: mean-pool (1, 128, 768) -> (768,) float32
  5. Augment, normalise, return tensors

Author: Research Team
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import albumentations as A
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2


# ---------------------------------------------------------------------------
# MRI Augmentation Pipelines
# ---------------------------------------------------------------------------

def get_train_transforms(image_size: Tuple[int, int] = (256, 256)) -> A.Compose:
    """Training augmentation pipeline. Input: (H, W, 3) uint8."""
    return A.Compose([
        A.Resize(height=image_size[0], width=image_size[1]),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.RandomRotate90(p=0.3),
        A.ShiftScaleRotate(
            shift_limit=0.05, scale_limit=0.1, rotate_limit=15,
            border_mode=0, p=0.5,
        ),
        A.ElasticTransform(alpha=120, sigma=120 * 0.05, p=0.3),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
        A.CoarseDropout(max_holes=8, max_height=16, max_width=16, fill_value=0, p=0.2),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


def get_val_transforms(image_size: Tuple[int, int] = (256, 256)) -> A.Compose:
    """Validation / test transforms (no augmentation)."""
    return A.Compose([
        A.Resize(height=image_size[0], width=image_size[1]),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


# ---------------------------------------------------------------------------
# Low-level loaders
# ---------------------------------------------------------------------------

def load_mri_slice(
    path: str,
    slice_axis: int = 2,
    slice_idx: Optional[int] = None,
) -> np.ndarray:
    """
    Load 3D FLAIR volume (128,128,128) and extract one 2D slice.

    Returns
    -------
    np.ndarray  shape (H, W, 3)  dtype uint8  range [0, 255]
    """
    vol = np.load(path).astype(np.float32)   # (128, 128, 128)
    n = vol.shape[slice_axis]
    if slice_idx is None:
        slice_idx = n // 2
    slice_idx = int(np.clip(slice_idx, 0, n - 1))

    if slice_axis == 0:
        slc = vol[slice_idx, :, :]
    elif slice_axis == 1:
        slc = vol[:, slice_idx, :]
    else:
        slc = vol[:, :, slice_idx]

    # Rescale to [0, 255] uint8
    s_min, s_max = float(slc.min()), float(slc.max())
    if s_max > s_min:
        slc = (slc - s_min) / (s_max - s_min) * 255.0
    else:
        slc = np.zeros_like(slc)
    slc = slc.astype(np.uint8)

    # Repeat to 3 channels for ResNet/CLIP encoders
    return np.stack([slc, slc, slc], axis=-1)   # (H, W, 3)


def load_mask_slice(
    path: str,
    slice_axis: int = 2,
    slice_idx: Optional[int] = None,
) -> np.ndarray:
    """
    Load 3D mask volume (128,128,128,4) and extract binary 2D slice.

    Returns
    -------
    np.ndarray  shape (H, W)  dtype uint8  values {0, 1}
    """
    vol = np.load(path).astype(np.float32)   # (128, 128, 128, 4)
    n = vol.shape[slice_axis]
    if slice_idx is None:
        slice_idx = n // 2
    slice_idx = int(np.clip(slice_idx, 0, n - 1))

    if slice_axis == 0:
        slc = vol[slice_idx, :, :, :]   # (H, W, 4)
    elif slice_axis == 1:
        slc = vol[:, slice_idx, :, :]
    else:
        slc = vol[:, :, slice_idx, :]   # (H, W, 4)

    # Binary tumour mask: any of first 3 channels (non-background) > 0
    binary = (slc[:, :, :3].sum(axis=-1) > 0).astype(np.uint8)
    return binary   # (H, W)


def load_text_embedding(path: str) -> np.ndarray:
    """
    Load pre-computed CLIP text embedding from .npy file.

    File format: (1, 128, 768)  float32
      1   = batch dimension
      128 = token sequence length
      768 = CLIP hidden dim

    Returns
    -------
    np.ndarray  shape (768,)  float32 — mean-pooled across tokens
    """
    emb = np.load(path).astype(np.float32)  # (1, 128, 768)
    return emb[0].mean(axis=0)              # (768,)


# ---------------------------------------------------------------------------
# Dataset Discovery & Manifest Building
# ---------------------------------------------------------------------------

def build_manifest(
    images_root: str,
    text_root: str,
    slices_per_volume: int = 20,
    slice_axis: int = 2,
    splits: Optional[List[str]] = None,
) -> List[Dict]:
    """
    Build a flat list of slice-level sample records.

    Mapping used:
        image_N.npy   <->  BraTS20_Training_{N+1}

    Each record contains:
        image_path : str   path to image .npy (3D volume)
        mask_path  : str   path to mask .npy  (empty if missing)
        text_path  : str   path to text embedding .npy (pre-computed CLIP)
        patient_id : str   e.g. "BraTS20_Training_001"
        img_idx    : int   N (0-indexed)
        slice_idx  : int   which axial slice to extract
        slice_axis : int
        split      : str   "train" or "val"

    Parameters
    ----------
    images_root       : path to FLAIR_BRATS2020_split/ (contains train/ val/)
    text_root         : path to TextBraTSData/
    slices_per_volume : how many 2D slices to extract per 3D volume
    slice_axis        : axis for slicing (2 = axial)
    splits            : which splits to include; None = all

    Returns
    -------
    List[Dict]
    """
    if splits is None:
        splits = ["train", "val"]

    # Compute evenly-spaced slice indices in the central region (skip black edges)
    vol_size = 128
    start = vol_size // 4      # 32
    end   = vol_size * 3 // 4  # 96
    slice_indices = np.linspace(start, end - 1, slices_per_volume, dtype=int).tolist()

    # Build lookup: img_idx -> {split, img_path, mask_path}
    img_lookup: Dict[int, Dict] = {}
    for split in splits:
        img_dir  = os.path.join(images_root, split, "images")
        mask_dir = os.path.join(images_root, split, "masks")
        if not os.path.isdir(img_dir):
            continue
        for fname in os.listdir(img_dir):
            if not fname.endswith(".npy"):
                continue
            try:
                idx = int(fname.replace("image_", "").replace(".npy", ""))
            except ValueError:
                continue
            mask_fname = f"mask_{idx}.npy"
            mask_path  = os.path.join(mask_dir, mask_fname)
            img_lookup[idx] = {
                "split":      split,
                "image_path": os.path.join(img_dir, fname),
                "mask_path":  mask_path if os.path.isfile(mask_path) else "",
            }

    print(f"[build_manifest] Found {len(img_lookup)} image volumes across splits={splits}")

    # Build records
    records = []
    for img_idx, info in sorted(img_lookup.items()):
        pat_num = img_idx + 1                                     # 1-indexed
        pid     = f"BraTS20_Training_{pat_num:03d}"
        pat_dir = os.path.join(text_root, pid)
        text_npy = os.path.join(pat_dir, f"{pid}_flair_text.npy")

        if not os.path.isfile(text_npy):
            # No text embedding for this patient → still usable for baseline
            text_npy = ""

        for s_idx in slice_indices:
            records.append({
                "image_path": info["image_path"],
                "mask_path":  info["mask_path"],
                "text_path":  text_npy,
                "patient_id": pid,
                "img_idx":    img_idx,
                "slice_idx":  s_idx,
                "slice_axis": slice_axis,
                "split":      info["split"],
            })

    print(f"[build_manifest] Total slice records: {len(records)}")
    return records


def split_manifest(
    records: List[Dict],
    train_ratio: float = 0.70,
    val_ratio: float   = 0.15,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Split a manifest into train / val / test at the PATIENT level
    (so all slices from the same patient stay in the same split).

    Parameters
    ----------
    records     : output of build_manifest()
    train_ratio : fraction for training   (default 0.70)
    val_ratio   : fraction for validation (default 0.15)
    seed        : random seed for reproducibility

    Returns
    -------
    (train_records, val_records, test_records)
    """
    # Group records by patient
    from collections import defaultdict
    pat_groups: Dict[str, List[Dict]] = defaultdict(list)
    for rec in records:
        pat_groups[rec["patient_id"]].append(rec)

    patients = sorted(pat_groups.keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)

    n = len(patients)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)

    train_pats = patients[:n_train]
    val_pats   = patients[n_train: n_train + n_val]
    test_pats  = patients[n_train + n_val:]

    train_recs = [r for p in train_pats for r in pat_groups[p]]
    val_recs   = [r for p in val_pats   for r in pat_groups[p]]
    test_recs  = [r for p in test_pats  for r in pat_groups[p]]

    print(f"[split_manifest] Patients: {n} -> "
          f"Train={len(train_pats)} ({len(train_recs)} slices) | "
          f"Val={len(val_pats)} ({len(val_recs)} slices) | "
          f"Test={len(test_pats)} ({len(test_recs)} slices)")

    return train_recs, val_recs, test_recs
