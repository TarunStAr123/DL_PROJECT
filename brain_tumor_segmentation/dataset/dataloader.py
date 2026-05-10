"""
dataset/dataloader.py
=====================
Factory functions to build PyTorch DataLoaders for all three splits.

Author: Research Team
"""

from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from dataset.dataset import BraTSBaselineDataset, BraTSMultimodalDataset


def build_baseline_loaders(
    train_manifest: List[Dict],
    val_manifest:   List[Dict],
    test_manifest:  List[Dict],
    image_size:     Tuple[int, int] = (256, 256),
    batch_size:     int  = 16,
    num_workers:    int  = 0,   # 0 = main process (safe on Windows)
    pin_memory:     bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build DataLoaders for the image-only baseline model.

    Note: num_workers defaults to 0 on Windows to avoid multiprocessing issues.
    Increase to 2-4 on Linux/Mac for faster data loading.

    Returns
    -------
    (train_loader, val_loader, test_loader)
    """
    train_ds = BraTSBaselineDataset(train_manifest, image_size, augment=True)
    val_ds   = BraTSBaselineDataset(val_manifest,   image_size, augment=False)
    test_ds  = BraTSBaselineDataset(test_manifest,  image_size, augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True if len(train_ds) >= batch_size else False,
    ) if len(train_ds) > 0 else None
    
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    ) if len(val_ds) > 0 else None
    
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    ) if len(test_ds) > 0 else None

    print(f"[DataLoader] Baseline | "
          f"train={len(train_ds)} | val={len(val_ds)} | test={len(test_ds)} slices")

    return train_loader, val_loader, test_loader


def build_multimodal_loaders(
    train_manifest: List[Dict],
    val_manifest:   List[Dict],
    test_manifest:  List[Dict],
    image_size:     Tuple[int, int] = (256, 256),
    batch_size:     int  = 16,
    num_workers:    int  = 0,   # 0 = safe on Windows
    pin_memory:     bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build DataLoaders for the multimodal (image + pre-computed text embedding) model.

    Returns
    -------
    (train_loader, val_loader, test_loader)
    """
    train_ds = BraTSMultimodalDataset(train_manifest, image_size, augment=True)
    val_ds   = BraTSMultimodalDataset(val_manifest,   image_size, augment=False)
    test_ds  = BraTSMultimodalDataset(test_manifest,  image_size, augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True if len(train_ds) >= batch_size else False,
    ) if len(train_ds) > 0 else None
    
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    ) if len(val_ds) > 0 else None
    
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    ) if len(test_ds) > 0 else None

    print(f"[DataLoader] Multimodal | "
          f"train={len(train_ds)} | val={len(val_ds)} | test={len(test_ds)} slices")

    return train_loader, val_loader, test_loader
