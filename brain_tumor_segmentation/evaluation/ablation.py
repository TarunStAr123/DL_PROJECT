"""
evaluation/ablation.py
======================
Ablation study runner.

Compares the baseline (image-only) and multimodal (image + text) models
on the same test set and generates a comprehensive comparison report.

Usage
-----
python -m evaluation.ablation \
    --baseline_ckpt  outputs/checkpoints/baseline_unet_best.pth \
    --multimodal_ckpt outputs/checkpoints/multimodal_unet_concat_best.pth \
    --mode concat

Author: Research Team
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from configs.config import get_baseline_config, get_multimodal_config
from dataset.preprocessing import build_manifest, split_manifest
from dataset.dataloader import build_baseline_loaders, build_multimodal_loaders
from models.baseline_unet import BaselineUNet
from models.multimodal_unet import MultimodalUNet
from evaluation.evaluator import Evaluator
from visualization.plot_metrics import plot_ablation_comparison
from utils.seed import set_seed, get_device


def run_ablation(args):
    set_seed(42)
    device = get_device("auto")

    # ── Config ────────────────────────────────────────────────────────────
    cfg_base  = get_baseline_config()
    cfg_multi = get_multimodal_config(fusion=args.mode)

    # ── Data ──────────────────────────────────────────────────────────────
    all_records = build_manifest(
        images_root=cfg_base.paths.images_root,
        text_root=cfg_base.paths.text_root,
    )
    _, _, test_manifest = split_manifest(all_records, seed=42)

    print(f"Test slices: {len(test_manifest)}")

    # ── Baseline loaders ──────────────────────────────────────────────────
    _, _, test_loader_base = build_baseline_loaders(
        [], [], test_manifest,
        image_size=cfg_base.data.image_size,
        batch_size=16,
        num_workers=0,
    )

    # ── Multimodal loaders ────────────────────────────────────────────────
    _, _, test_loader_multi = build_multimodal_loaders(
        [], [], test_manifest,
        image_size=cfg_multi.data.image_size,
        batch_size=16,
        num_workers=0,
    )

    # ── Models ────────────────────────────────────────────────────────────
    baseline_model = BaselineUNet(
        encoder_name=cfg_base.model.encoder_name,
        encoder_weights=None,    # no weights needed for eval
    )
    multimodal_model = MultimodalUNet(
        encoder_name=cfg_multi.model.encoder_name,
        encoder_weights=None,
        fusion_type=args.mode,
    )

    # Load checkpoints
    if args.baseline_ckpt and os.path.isfile(args.baseline_ckpt):
        state = torch.load(args.baseline_ckpt, map_location=device)
        baseline_model.load_state_dict(state["model_state"])
        print(f"Loaded baseline: {args.baseline_ckpt}")
    else:
        print("[WARNING] No baseline checkpoint found – using random weights.")

    if args.multimodal_ckpt and os.path.isfile(args.multimodal_ckpt):
        state = torch.load(args.multimodal_ckpt, map_location=device)
        multimodal_model.load_state_dict(state["model_state"])
        print(f"Loaded multimodal: {args.multimodal_ckpt}")
    else:
        print("[WARNING] No multimodal checkpoint found – using random weights.")

    # ── Evaluate baseline ─────────────────────────────────────────────────
    save_dir = cfg_base.paths.pred_dir
    eval_base = Evaluator(
        model=baseline_model.to(device),
        dataloader=test_loader_base,
        device=device,
        is_multimodal=False,
        save_dir=save_dir,
        experiment_name="ablation_baseline",
    )
    baseline_metrics = eval_base.evaluate(compute_hd=True, save_visuals=True)

    # ── Evaluate multimodal ───────────────────────────────────────────────
    eval_multi = Evaluator(
        model=multimodal_model.to(device),
        dataloader=test_loader_multi,
        device=device,
        is_multimodal=True,
        save_dir=save_dir,
        experiment_name=f"ablation_multimodal_{args.mode}",
    )
    multimodal_metrics = eval_multi.evaluate(compute_hd=True, save_visuals=True)

    # ── Comparison table ──────────────────────────────────────────────────
    print("\n" + "="*65)
    print("ABLATION STUDY RESULTS")
    print("="*65)
    print(f"{'Metric':<20}  {'Baseline':>10}  {'Multimodal':>12}  {'Δ':>8}")
    print("-"*65)
    for k in ["dice", "iou", "precision", "recall", "hausdorff95"]:
        bv = baseline_metrics.get(k, float("nan"))
        mv = multimodal_metrics.get(k, float("nan"))
        delta = mv - bv if not (np.isnan(bv) or np.isnan(mv)) else float("nan")
        sign  = "+" if delta >= 0 else ""
        print(f"  {k:<18}  {bv:>10.4f}  {mv:>12.4f}  {sign}{delta:>7.4f}")
    print("="*65)

    # ── Bar chart ─────────────────────────────────────────────────────────
    plot_path = os.path.join(
        cfg_base.paths.plot_dir, f"ablation_{args.mode}.png"
    )
    plot_ablation_comparison(
        baseline_metrics=baseline_metrics,
        multimodal_metrics=multimodal_metrics,
        save_path=plot_path,
    )

    # ── Save JSON ─────────────────────────────────────────────────────────
    report = {
        "baseline":   baseline_metrics,
        "multimodal": multimodal_metrics,
        "improvement": {
            k: multimodal_metrics.get(k, 0) - baseline_metrics.get(k, 0)
            for k in baseline_metrics
        },
    }
    json_path = os.path.join(save_dir, f"ablation_{args.mode}.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved JSON report → {json_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ablation Study")
    parser.add_argument("--baseline_ckpt",   type=str, default=None)
    parser.add_argument("--multimodal_ckpt", type=str, default=None)
    parser.add_argument("--mode", type=str, default="concat",
                        choices=["concat", "cross_attention"])
    args = parser.parse_args()
    run_ablation(args)
