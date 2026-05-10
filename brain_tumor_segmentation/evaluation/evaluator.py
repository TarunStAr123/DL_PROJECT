"""
evaluation/evaluator.py
=======================
Full evaluation pipeline for test-set assessment.

Computes all metrics, generates visualisations, and writes a CSV report.

Author: Research Team
"""

import csv
import os
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from evaluation.metrics import compute_all_metrics
from visualization.segmentation_vis import visualise_batch


class Evaluator:
    """
    Runs full evaluation on a test DataLoader.

    Parameters
    ----------
    model          : nn.Module  trained model
    dataloader     : DataLoader  test set
    device         : torch.device
    threshold      : float  binarisation threshold
    is_multimodal  : bool   whether model expects text_tokens
    save_dir       : str    directory for output CSV and visualisations
    experiment_name: str    prefix for output files
    """

    def __init__(
        self,
        model:          nn.Module,
        dataloader,
        device:         torch.device,
        threshold:      float = 0.5,
        is_multimodal:  bool  = False,
        save_dir:       str   = "outputs/predictions",
        experiment_name: str  = "test",
    ) -> None:
        self.model           = model
        self.dataloader      = dataloader
        self.device          = device
        self.threshold       = threshold
        self.is_multimodal   = is_multimodal
        self.save_dir        = save_dir
        self.experiment_name = experiment_name
        os.makedirs(save_dir, exist_ok=True)

    def evaluate(self, compute_hd: bool = True, save_visuals: bool = True) -> Dict[str, float]:
        """
        Run evaluation and return aggregated metrics.

        Parameters
        ----------
        compute_hd    : whether to compute slow Hausdorff distance
        save_visuals  : whether to save segmentation panel PNGs

        Returns
        -------
        dict with mean metrics over the test set
        """
        self.model.eval()

        all_images  = []
        all_preds   = []
        all_gts     = []
        all_metrics = []

        with torch.no_grad():
            for batch in tqdm(self.dataloader, desc="Evaluating", leave=True):
                images = batch["image"].to(self.device)
                masks  = batch["mask"].to(self.device)

                if self.is_multimodal and "text_embed" in batch:
                    text_embed = batch["text_embed"].to(self.device)
                    logits = self.model(images, text_embed)
                else:
                    logits = self.model(images)

                m = compute_all_metrics(
                    logits, masks, self.threshold, compute_hd=compute_hd
                )
                all_metrics.append(m)

                all_images.append(images.cpu())
                all_preds.append(logits.cpu())
                all_gts.append(masks.cpu())

        # ── Aggregate metrics ────────────────────────────────────────────
        aggregated: Dict[str, float] = {}
        for key in all_metrics[0].keys():
            vals = [m[key] for m in all_metrics if not np.isnan(m[key])]
            aggregated[key] = float(np.mean(vals)) if vals else float("nan")

        # ── Print results ────────────────────────────────────────────────
        print("\n" + "="*50)
        print(f"TEST RESULTS  [{self.experiment_name}]")
        print("="*50)
        for k, v in aggregated.items():
            print(f"  {k:20s}: {v:.4f}")
        print("="*50)

        # ── Save CSV ─────────────────────────────────────────────────────
        csv_path = os.path.join(
            self.save_dir, f"{self.experiment_name}_results.csv"
        )
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["metric", "value"])
            for k, v in aggregated.items():
                writer.writerow([k, f"{v:.6f}"])
        print(f"  Saved results CSV → {csv_path}")

        # ── Save visualisations ──────────────────────────────────────────
        if save_visuals and all_images:
            images_cat = torch.cat(all_images[:1], dim=0)   # first batch only
            preds_cat  = torch.cat(all_preds[:1],  dim=0)
            gts_cat    = torch.cat(all_gts[:1],    dim=0)
            visualise_batch(
                images_cat, gts_cat, preds_cat,
                save_dir=self.save_dir,
                prefix=self.experiment_name,
                n_samples=8,
                threshold=self.threshold,
            )

        return aggregated
