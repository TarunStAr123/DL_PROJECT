"""
dataset/dataset.py
==================
PyTorch Dataset classes for BraTS 2020 multimodal segmentation.

Two dataset variants:
  - BraTSBaselineDataset  : image + mask only (no text)
  - BraTSMultimodalDataset: image + mask + pre-computed CLIP text embedding

Both accept a flat manifest (list of dicts) produced by
dataset.preprocessing.build_manifest() / split_manifest().

Author: Research Team
"""

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from dataset.preprocessing import (
    get_train_transforms,
    get_val_transforms,
    load_mri_slice,
    load_mask_slice,
    load_text_embedding,
)


class BraTSBaselineDataset(Dataset):
    """
    Image-only dataset for the baseline UNet model.

    Returns a dict with keys:
        image      : torch.Tensor (3, H, W)  float32  normalised
        mask       : torch.Tensor (1, H, W)  float32  {0.0, 1.0}
        patient_id : str
        img_idx    : int
        slice_idx  : int
    """

    def __init__(
        self,
        manifest: List[Dict],
        image_size: Tuple[int, int] = (256, 256),
        augment: bool = False,
        transform: Optional[Callable] = None,
    ) -> None:
        self.manifest   = manifest
        self.image_size = image_size
        self.augment    = augment
        self.transform  = transform or (
            get_train_transforms(image_size) if augment
            else get_val_transforms(image_size)
        )

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> Dict:
        rec = self.manifest[idx]

        # Load MRI slice: (H, W, 3) uint8
        image = load_mri_slice(
            rec["image_path"],
            slice_axis=rec["slice_axis"],
            slice_idx=rec["slice_idx"],
        )

        # Load mask slice: (H, W) uint8 binary
        if rec["mask_path"]:
            mask = load_mask_slice(
                rec["mask_path"],
                slice_axis=rec["slice_axis"],
                slice_idx=rec["slice_idx"],
            )
        else:
            # No mask available — return zeros (for inference only)
            mask = np.zeros(image.shape[:2], dtype=np.uint8)

        # Apply albumentations transforms
        augmented = self.transform(image=image, mask=mask)
        image_t   = augmented["image"]                   # (3, H, W) float32 tensor
        mask_t    = augmented["mask"].unsqueeze(0).float()  # (1, H, W) float32

        return {
            "image":      image_t,
            "mask":       mask_t,
            "patient_id": rec["patient_id"],
            "img_idx":    rec["img_idx"],
            "slice_idx":  rec["slice_idx"],
        }


class BraTSMultimodalDataset(Dataset):
    """
    Multimodal dataset: image + pre-computed CLIP text embedding + mask.

    Returns a dict with keys:
        image       : torch.Tensor (3, H, W)   float32  normalised
        mask        : torch.Tensor (1, H, W)   float32  {0.0, 1.0}
        text_embed  : torch.Tensor (768,)      float32  mean-pooled CLIP embedding
        patient_id  : str
        img_idx     : int
        slice_idx   : int

    Note: text_embed is (768,) — mean-pooled across the 128 token positions
          from the (1, 128, 768) pre-computed CLIP embedding file.
          If no text embedding is available, a zero vector is returned.
    """

    def __init__(
        self,
        manifest: List[Dict],
        image_size: Tuple[int, int] = (256, 256),
        augment: bool = False,
        transform: Optional[Callable] = None,
        text_embed_dim: int = 768,
    ) -> None:
        self.manifest       = manifest
        self.image_size     = image_size
        self.augment        = augment
        self.text_embed_dim = text_embed_dim
        self.transform      = transform or (
            get_train_transforms(image_size) if augment
            else get_val_transforms(image_size)
        )

        # Cache text embeddings in memory (they're small: 369 × 3 KB each)
        self._text_cache: Dict[str, np.ndarray] = {}

    def _get_text_embedding(self, text_path: str) -> np.ndarray:
        """Load or retrieve cached text embedding."""
        if not text_path:
            return np.zeros(self.text_embed_dim, dtype=np.float32)
        if text_path not in self._text_cache:
            self._text_cache[text_path] = load_text_embedding(text_path)
        return self._text_cache[text_path]

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> Dict:
        rec = self.manifest[idx]

        # ── MRI image slice ───────────────────────────────────────────────
        image = load_mri_slice(
            rec["image_path"],
            slice_axis=rec["slice_axis"],
            slice_idx=rec["slice_idx"],
        )

        # ── Mask slice ────────────────────────────────────────────────────
        if rec["mask_path"]:
            mask = load_mask_slice(
                rec["mask_path"],
                slice_axis=rec["slice_axis"],
                slice_idx=rec["slice_idx"],
            )
        else:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)

        # ── Albumentations transforms ─────────────────────────────────────
        augmented = self.transform(image=image, mask=mask)
        image_t   = augmented["image"]
        mask_t    = augmented["mask"].unsqueeze(0).float()

        # ── Text embedding ────────────────────────────────────────────────
        text_np   = self._get_text_embedding(rec["text_path"])  # (768,)
        text_t    = torch.from_numpy(text_np)                   # (768,)

        return {
            "image":      image_t,
            "mask":       mask_t,
            "text_embed": text_t,
            "patient_id": rec["patient_id"],
            "img_idx":    rec["img_idx"],
            "slice_idx":  rec["slice_idx"],
        }
