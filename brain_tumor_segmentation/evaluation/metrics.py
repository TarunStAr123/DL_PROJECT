"""
evaluation/metrics.py
=====================
Segmentation evaluation metrics for the BraTS 2020 project.

Metrics implemented
-------------------
1. Dice Coefficient
2. IoU (Jaccard Index)
3. Hausdorff Distance (95th percentile)
4. Precision
5. Recall (Sensitivity)

All metrics work on binary tensors (predicted & ground-truth masks).

Author: Research Team
"""

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from typing import Dict, Optional


# ─────────────────────────────────────────────────────────────────────────────
# Tensor-based (fast, batched) metrics
# ─────────────────────────────────────────────────────────────────────────────

def dice_coefficient(
    preds:   torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    smooth:    float = 1e-6,
) -> float:
    """
    Compute mean Dice coefficient over a batch.

    Parameters
    ----------
    preds     : (B, 1, H, W)  raw logits or probabilities
    targets   : (B, 1, H, W)  binary ground-truth {0, 1}
    threshold : float          binarisation threshold for predictions
    smooth    : float          Laplace smoothing

    Returns
    -------
    float  mean Dice score across the batch
    """
    probs  = torch.sigmoid(preds) if preds.min() < 0 else preds
    binary = (probs > threshold).float()
    targets = targets.float()

    # Flatten spatial dims
    binary  = binary.view(binary.size(0), -1)    # (B, H*W)
    targets = targets.view(targets.size(0), -1)

    intersection = (binary * targets).sum(dim=1)          # (B,)
    union        = binary.sum(dim=1) + targets.sum(dim=1)  # (B,)

    dice = (2.0 * intersection + smooth) / (union + smooth)
    return dice.mean().item()


def iou_score(
    preds:     torch.Tensor,
    targets:   torch.Tensor,
    threshold: float = 0.5,
    smooth:    float = 1e-6,
) -> float:
    """
    Compute mean Intersection-over-Union (Jaccard index).

    Parameters
    ----------
    preds     : (B, 1, H, W)
    targets   : (B, 1, H, W)
    threshold : float
    smooth    : float

    Returns
    -------
    float  mean IoU across the batch
    """
    probs  = torch.sigmoid(preds) if preds.min() < 0 else preds
    binary = (probs > threshold).float()
    targets = targets.float()

    binary  = binary.view(binary.size(0), -1)
    targets = targets.view(targets.size(0), -1)

    intersection = (binary * targets).sum(dim=1)
    union        = binary.sum(dim=1) + targets.sum(dim=1) - intersection

    iou = (intersection + smooth) / (union + smooth)
    return iou.mean().item()


def precision_recall(
    preds:     torch.Tensor,
    targets:   torch.Tensor,
    threshold: float = 0.5,
    smooth:    float = 1e-6,
) -> Dict[str, float]:
    """
    Compute precision and recall.

    Returns
    -------
    dict with keys "precision" and "recall"
    """
    probs  = torch.sigmoid(preds) if preds.min() < 0 else preds
    binary = (probs > threshold).float()
    targets = targets.float()

    binary  = binary.view(binary.size(0), -1)
    targets = targets.view(targets.size(0), -1)

    tp = (binary * targets).sum(dim=1)
    fp = (binary * (1 - targets)).sum(dim=1)
    fn = ((1 - binary) * targets).sum(dim=1)

    precision = (tp + smooth) / (tp + fp + smooth)
    recall    = (tp + smooth) / (tp + fn + smooth)

    return {
        "precision": precision.mean().item(),
        "recall":    recall.mean().item(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Numpy-based Hausdorff Distance
# ─────────────────────────────────────────────────────────────────────────────

def hausdorff_distance_95(
    pred_mask:   np.ndarray,
    target_mask: np.ndarray,
) -> float:
    """
    Compute the 95th-percentile Hausdorff Distance between two binary masks.

    This is the standard metric used in BraTS leaderboards.

    Parameters
    ----------
    pred_mask   : (H, W)  binary numpy array {0, 1}
    target_mask : (H, W)  binary numpy array {0, 1}

    Returns
    -------
    float   HD95 in pixels (≈ mm if isotropic spacing=1mm)
            Returns 0.0 if both masks are empty.
            Returns 373.12 (diagonal of 256×256) if only one mask is empty.
    """
    pred_bool   = pred_mask.astype(bool)
    target_bool = target_mask.astype(bool)

    # Both empty → perfect overlap
    if not pred_bool.any() and not target_bool.any():
        return 0.0

    # One empty → worst case distance
    if not pred_bool.any() or not target_bool.any():
        return float(np.sqrt(pred_mask.shape[0]**2 + pred_mask.shape[1]**2))

    # Distance transform: distance from every background pixel to nearest
    # foreground pixel
    dist_pred   = distance_transform_edt(~pred_bool)
    dist_target = distance_transform_edt(~target_bool)

    # Surface distances
    pred_surface   = dist_target[pred_bool]    # pred points → target boundary
    target_surface = dist_pred[target_bool]    # target points → pred boundary

    all_distances = np.concatenate([pred_surface, target_surface])
    return float(np.percentile(all_distances, 95))


def batch_hausdorff_95(
    preds:     torch.Tensor,
    targets:   torch.Tensor,
    threshold: float = 0.5,
) -> float:
    """
    Compute mean HD95 over a batch.

    Parameters
    ----------
    preds   : (B, 1, H, W)
    targets : (B, 1, H, W)

    Returns
    -------
    float  mean HD95
    """
    probs  = torch.sigmoid(preds) if preds.min() < 0 else preds
    binary = (probs > threshold).cpu().numpy()    # (B, 1, H, W)
    gts    = targets.cpu().numpy()                # (B, 1, H, W)

    hd_scores = []
    for i in range(binary.shape[0]):
        pred_mask = binary[i, 0]   # (H, W)
        gt_mask   = gts[i, 0]      # (H, W)
        hd_scores.append(hausdorff_distance_95(pred_mask, gt_mask))

    return float(np.mean(hd_scores))


# ─────────────────────────────────────────────────────────────────────────────
# All-in-one evaluator
# ─────────────────────────────────────────────────────────────────────────────

def compute_all_metrics(
    preds:     torch.Tensor,
    targets:   torch.Tensor,
    threshold: float = 0.5,
    compute_hd: bool = True,
) -> Dict[str, float]:
    """
    Compute all evaluation metrics in a single call.

    Parameters
    ----------
    preds      : (B, 1, H, W)  model logits or probabilities
    targets    : (B, 1, H, W)  binary ground-truth
    threshold  : float
    compute_hd : bool  Set False to skip (slow) Hausdorff computation.

    Returns
    -------
    dict with keys: dice, iou, precision, recall, hausdorff95
    """
    metrics: Dict[str, float] = {}

    metrics["dice"] = dice_coefficient(preds, targets, threshold)
    metrics["iou"]  = iou_score(preds, targets, threshold)

    pr = precision_recall(preds, targets, threshold)
    metrics["precision"] = pr["precision"]
    metrics["recall"]    = pr["recall"]

    if compute_hd:
        metrics["hausdorff95"] = batch_hausdorff_95(preds, targets, threshold)
    else:
        metrics["hausdorff95"] = float("nan")

    return metrics
