"""
visualization/plot_metrics.py
=============================
Training curve visualisation — Dice, IoU, and Loss vs Epoch.

Author: Research Team
"""

import os
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")   # headless backend for server environments
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Colour palette
# ─────────────────────────────────────────────────────────────────────────────
TRAIN_COLOR = "#4C72B0"   # steel blue
VAL_COLOR   = "#DD8452"   # burnt orange
BASELINE_COLOR    = "#55A868"  # green
MULTIMODAL_COLOR  = "#C44E52"  # red


def _extract_metric(history: List[Dict], key: str) -> List[float]:
    """Safely extract a metric across all epochs."""
    return [ep.get(key, float("nan")) for ep in history]


def plot_training_curves(
    train_history: List[Dict],
    val_history:   List[Dict],
    save_path:     str,
    title:         str = "Training Curves",
) -> None:
    """
    Plot Dice, IoU, and Loss vs Epoch in a 1×3 grid.

    Parameters
    ----------
    train_history : list of dicts, one per epoch
    val_history   : list of dicts, one per epoch
    save_path     : where to save the PNG
    title         : figure title
    """
    epochs = list(range(1, len(train_history) + 1))

    train_dice = _extract_metric(train_history, "dice")
    val_dice   = _extract_metric(val_history,   "dice")
    train_iou  = _extract_metric(train_history, "iou")
    val_iou    = _extract_metric(val_history,   "iou")
    train_loss = _extract_metric(train_history, "loss")
    val_loss   = _extract_metric(val_history,   "loss")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # ── Dice ─────────────────────────────────────────────────────────────
    ax = axes[0]
    ax.plot(epochs, train_dice, color=TRAIN_COLOR, label="Train Dice", linewidth=2)
    ax.plot(epochs, val_dice,   color=VAL_COLOR,   label="Val Dice",   linewidth=2, linestyle="--")
    ax.set_title("Dice Coefficient", fontsize=12)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Dice")
    ax.legend(); ax.grid(alpha=0.3)
    ax.set_ylim(0, 1)

    # ── IoU ──────────────────────────────────────────────────────────────
    ax = axes[1]
    ax.plot(epochs, train_iou, color=TRAIN_COLOR, label="Train IoU", linewidth=2)
    ax.plot(epochs, val_iou,   color=VAL_COLOR,   label="Val IoU",   linewidth=2, linestyle="--")
    ax.set_title("IoU (Jaccard)", fontsize=12)
    ax.set_xlabel("Epoch"); ax.set_ylabel("IoU")
    ax.legend(); ax.grid(alpha=0.3)
    ax.set_ylim(0, 1)

    # ── Loss ─────────────────────────────────────────────────────────────
    ax = axes[2]
    ax.plot(epochs, train_loss, color=TRAIN_COLOR, label="Train Loss", linewidth=2)
    ax.plot(epochs, val_loss,   color=VAL_COLOR,   label="Val Loss",   linewidth=2, linestyle="--")
    ax.set_title("Combined Loss (Dice + BCE)", fontsize=12)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.legend(); ax.grid(alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[plot] Saved training curves → {save_path}")


def plot_ablation_comparison(
    baseline_metrics:   Dict[str, float],
    multimodal_metrics: Dict[str, float],
    save_path:          str,
    metric_keys:        List[str] = ["dice", "iou", "precision", "recall"],
) -> None:
    """
    Bar chart comparing baseline vs multimodal model on test metrics.

    Parameters
    ----------
    baseline_metrics   : dict of metric_name → value
    multimodal_metrics : dict of metric_name → value
    save_path          : output PNG path
    metric_keys        : metrics to display
    """
    labels = [k.capitalize() for k in metric_keys]
    base_vals  = [baseline_metrics.get(k, 0.0)   for k in metric_keys]
    multi_vals = [multimodal_metrics.get(k, 0.0)  for k in metric_keys]

    x      = np.arange(len(labels))
    width  = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width/2, base_vals,  width, label="Baseline (MRI only)",
                   color=BASELINE_COLOR, alpha=0.85)
    bars2 = ax.bar(x + width/2, multi_vals, width, label="Multimodal (MRI + Text)",
                   color=MULTIMODAL_COLOR, alpha=0.85)

    # Add value labels on bars
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Ablation Study: Baseline vs Multimodal", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[plot] Saved ablation comparison → {save_path}")
