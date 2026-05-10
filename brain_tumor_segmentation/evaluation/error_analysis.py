"""
evaluation/error_analysis.py
=============================
Error analysis module:
  - Per-sample Dice score distribution
  - Failure case detection (worst Dice scores)
  - False positive / false negative visualisation

Author: Research Team
"""

import os
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from evaluation.metrics import dice_coefficient


def compute_per_sample_dice(
    model:         nn.Module,
    dataloader,
    device:        torch.device,
    is_multimodal: bool = False,
    threshold:     float = 0.5,
) -> Tuple[List[float], List[str], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    """
    Compute per-sample Dice scores for the entire dataset.

    Returns
    -------
    dice_scores  : List[float]
    patient_ids  : List[str]
    images_list  : List[Tensor]  (stored for visualisation of failure cases)
    preds_list   : List[Tensor]
    gts_list     : List[Tensor]
    """
    model.eval()
    dice_scores  = []
    patient_ids  = []
    images_list  = []
    preds_list   = []
    gts_list     = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Error analysis", leave=False):
            images = batch["image"].to(device)
            masks  = batch["mask"].to(device)
            pids   = batch.get("patient_id", ["?"] * images.size(0))

            if is_multimodal and "text_embed" in batch:
                text_embed = batch["text_embed"].to(device)
                logits = model(images, text_embed)
            else:
                logits = model(images)

            probs = torch.sigmoid(logits)

            for b in range(images.size(0)):
                dice = dice_coefficient(
                    logits[b:b+1], masks[b:b+1], threshold=threshold
                )
                dice_scores.append(dice)
                patient_ids.append(pids[b] if isinstance(pids, (list, tuple)) else str(pids[b]))
                images_list.append(images[b].cpu())
                preds_list.append(probs[b].cpu())
                gts_list.append(masks[b].cpu())

    return dice_scores, patient_ids, images_list, preds_list, gts_list


def plot_dice_distribution(
    dice_scores: List[float],
    save_path:   str,
    title:       str = "Per-Sample Dice Score Distribution",
) -> None:
    """
    Histogram of per-sample Dice scores with mean/median lines.

    Parameters
    ----------
    dice_scores : list of per-sample Dice values
    save_path   : output PNG path
    """
    scores = np.array(dice_scores)
    mean   = scores.mean()
    median = np.median(scores)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(scores, bins=40, color="#4C72B0", alpha=0.8, edgecolor="white")
    ax.axvline(mean,   color="#C44E52", linewidth=2, linestyle="-",  label=f"Mean={mean:.3f}")
    ax.axvline(median, color="#DD8452", linewidth=2, linestyle="--", label=f"Median={median:.3f}")

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Dice Score", fontsize=11)
    ax.set_ylabel("Count",      fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[error_analysis] Saved Dice distribution → {save_path}")


def visualise_failure_cases(
    dice_scores:  List[float],
    patient_ids:  List[str],
    images_list:  List[torch.Tensor],
    preds_list:   List[torch.Tensor],
    gts_list:     List[torch.Tensor],
    save_dir:     str,
    n_worst:      int = 8,
    threshold:    float = 0.5,
) -> None:
    """
    Identify and visualise the n_worst Dice-scoring samples (failure cases).

    Shows: MRI | GT | Pred | FP map | FN map

    Parameters
    ----------
    n_worst : number of worst samples to visualise
    """
    MEAN = np.array([0.485, 0.456, 0.406])
    STD  = np.array([0.229, 0.224, 0.225])

    os.makedirs(save_dir, exist_ok=True)
    scores_arr = np.array(dice_scores)
    # Indices sorted from worst to best
    worst_idx = np.argsort(scores_arr)[:n_worst]

    for rank, idx in enumerate(worst_idx):
        dice  = dice_scores[idx]
        pid   = patient_ids[idx]
        img_t = images_list[idx]   # (3, H, W)
        pred_t = preds_list[idx]   # (1, H, W)
        gt_t  = gts_list[idx]      # (1, H, W)

        # Convert tensors to numpy
        img_np   = img_t.numpy().transpose(1, 2, 0)
        img_np   = np.clip(img_np * STD + MEAN, 0, 1)
        pred_np  = (pred_t.squeeze().numpy() > threshold).astype(np.uint8)
        gt_np    = gt_t.squeeze().numpy().astype(np.uint8)

        # FP and FN maps
        fp_map = ((pred_np == 1) & (gt_np == 0)).astype(np.uint8)   # predicted tumour, not in GT
        fn_map = ((pred_np == 0) & (gt_np == 1)).astype(np.uint8)   # missed tumour

        fig, axes = plt.subplots(1, 5, figsize=(20, 4))
        fig.suptitle(
            f"Failure Case #{rank+1}  |  Patient: {pid}  |  Dice={dice:.3f}",
            fontsize=11, fontweight="bold",
        )

        axes[0].imshow(img_np, cmap="gray");   axes[0].set_title("MRI Input");       axes[0].axis("off")
        axes[1].imshow(gt_np,  cmap="Greens"); axes[1].set_title("Ground Truth");    axes[1].axis("off")
        axes[2].imshow(pred_np,cmap="Blues");  axes[2].set_title("Prediction");      axes[2].axis("off")
        axes[3].imshow(fp_map, cmap="Reds");   axes[3].set_title("False Positives"); axes[3].axis("off")
        axes[4].imshow(fn_map, cmap="Oranges");axes[4].set_title("False Negatives"); axes[4].axis("off")

        save_path = os.path.join(save_dir, f"failure_rank{rank+1:02d}_dice{dice:.3f}.png")
        plt.tight_layout()
        plt.savefig(save_path, dpi=100, bbox_inches="tight")
        plt.close()

    print(f"[error_analysis] Saved {n_worst} failure case panels → {save_dir}")


def print_error_summary(dice_scores: List[float]) -> None:
    """Print summary statistics of the error analysis."""
    scores = np.array(dice_scores)
    print("\n" + "="*50)
    print("ERROR ANALYSIS SUMMARY")
    print("="*50)
    print(f"  Total samples : {len(scores)}")
    print(f"  Mean Dice     : {scores.mean():.4f}")
    print(f"  Median Dice   : {np.median(scores):.4f}")
    print(f"  Std Dice      : {scores.std():.4f}")
    print(f"  Min Dice      : {scores.min():.4f}")
    print(f"  Max Dice      : {scores.max():.4f}")
    print(f"  Dice < 0.5    : {(scores < 0.5).sum()} ({100*(scores<0.5).mean():.1f}%)")
    print(f"  Dice < 0.7    : {(scores < 0.7).sum()} ({100*(scores<0.7).mean():.1f}%)")
    print(f"  Dice >= 0.9   : {(scores >= 0.9).sum()} ({100*(scores>=0.9).mean():.1f}%)")
    print("="*50)
