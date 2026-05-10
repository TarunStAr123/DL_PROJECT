"""
visualization/segmentation_vis.py
==================================
Segmentation result visualiser.

Generates side-by-side panels:
  MRI input | Ground-truth mask | Predicted mask | Overlay

Author: Research Team
"""

import os
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch


def _tensor_to_numpy_image(t: torch.Tensor) -> np.ndarray:
    """
    Convert a (3, H, W) normalised float tensor to a (H, W, 3) uint8 array.
    Handles ImageNet normalisation denormalisation.
    """
    MEAN = np.array([0.485, 0.456, 0.406])
    STD  = np.array([0.229, 0.224, 0.225])

    img = t.cpu().float().numpy()     # (3, H, W)
    img = img.transpose(1, 2, 0)      # (H, W, 3)
    img = img * STD + MEAN            # denormalise
    img = np.clip(img, 0, 1)
    return (img * 255).astype(np.uint8)


def _tensor_to_numpy_mask(m: torch.Tensor) -> np.ndarray:
    """Convert (1, H, W) or (H, W) mask tensor to (H, W) uint8."""
    mask = m.cpu().float()
    if mask.ndim == 3:
        mask = mask.squeeze(0)
    return (mask.numpy() > 0.5).astype(np.uint8)


def visualise_batch(
    images:      torch.Tensor,   # (B, 3, H, W)
    masks_gt:    torch.Tensor,   # (B, 1, H, W)
    masks_pred:  torch.Tensor,   # (B, 1, H, W)  logits or probs
    save_dir:    str,
    prefix:      str  = "vis",
    n_samples:   int  = 8,
    threshold:   float = 0.5,
) -> None:
    """
    Save a grid of (Input | GT mask | Pred mask | Overlay) for up to n_samples.

    Parameters
    ----------
    images     : batch of MRI images
    masks_gt   : ground-truth binary masks
    masks_pred : model predictions (logits)
    save_dir   : directory to save PNG files
    prefix     : filename prefix
    n_samples  : number of samples to visualise
    threshold  : binarisation threshold
    """
    os.makedirs(save_dir, exist_ok=True)
    probs = torch.sigmoid(masks_pred) if masks_pred.min() < 0 else masks_pred
    n = min(n_samples, images.shape[0])

    for i in range(n):
        img    = _tensor_to_numpy_image(images[i])      # (H, W, 3)  uint8
        gt     = _tensor_to_numpy_mask(masks_gt[i])     # (H, W)     uint8
        pred   = _tensor_to_numpy_mask(probs[i])        # (H, W)     uint8

        # Build overlay: MRI in grey, GT in green, Pred in red
        overlay = img.copy()
        
        # Only apply color where the mask is 1 (foreground)
        overlay[gt == 1]   = [0,   200, 0]    # GT = green
        overlay[pred == 1] = [200, 0,   0]    # Pred = red
        # Where both agree AND are foreground → yellow
        both = (gt == 1) & (pred == 1)
        overlay[both] = [200, 200, 0]

        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        titles = ["MRI (FLAIR)", "Ground Truth", "Prediction", "Overlay"]
        data   = [img, gt * 255, pred * 255, overlay]
        cmaps  = ["gray", "gray", "gray", None]

        for ax, title, d, cmap in zip(axes, titles, data, cmaps):
            if cmap:
                ax.imshow(d, cmap=cmap)
            else:
                ax.imshow(d)
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax.axis("off")

        # Legend for overlay
        legend = [
            mpatches.Patch(color="green",  label="GT tumour"),
            mpatches.Patch(color="red",    label="Predicted"),
            mpatches.Patch(color="yellow", label="Agreement"),
        ]
        axes[3].legend(handles=legend, loc="lower right", fontsize=7)

        save_path = os.path.join(save_dir, f"{prefix}_sample{i:03d}.png")
        plt.tight_layout()
        plt.savefig(save_path, dpi=100, bbox_inches="tight")
        plt.close()

    print(f"[vis] Saved {n} segmentation panels → {save_dir}")
