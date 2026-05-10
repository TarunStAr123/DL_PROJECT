"""
train.py
========
Main training entry point for the Brain Tumor Segmentation project.

Supports three modes:
  1. baseline      -- image-only UNet (no text)
  2. multimodal    -- UNet + pre-computed CLIP text embedding (concat fusion)
  3. multimodal_ca -- UNet + pre-computed CLIP text embedding (cross-attention)

The text embeddings are pre-computed (1,128,768) CLIP features stored per-patient.
No CLIP model download is needed at runtime.

Usage
-----
# Train baseline UNet
python train.py --mode baseline

# Train multimodal model with concatenation fusion
python train.py --mode multimodal

# Train multimodal model with cross-attention fusion
python train.py --mode multimodal_ca

# Resume from checkpoint
python train.py --mode multimodal --resume outputs/checkpoints/multimodal_unet_concat_best.pth

# Custom batch size and epochs
python train.py --mode baseline --batch_size 8 --epochs 30

Author: Research Team
"""

import argparse
import json
import os
import sys

import torch

# Add project root to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.config import Config, get_baseline_config, get_multimodal_config
from dataset.preprocessing import build_manifest, split_manifest
from dataset.dataloader import build_baseline_loaders, build_multimodal_loaders
from models.baseline_unet import BaselineUNet
from models.multimodal_unet import MultimodalUNet
from training.trainer import Trainer
from utils.seed import set_seed, get_device
from utils.logger import Logger
from visualization.plot_metrics import plot_training_curves


# ---------------------------------------------------------------------------
# CLI argument parser
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Text-Guided Brain Tumor Segmentation Training"
    )
    parser.add_argument(
        "--mode", type=str, default="baseline",
        choices=["baseline", "multimodal", "multimodal_ca"],
        help="Training mode: baseline (image-only) or multimodal (image+text)",
    )
    parser.add_argument(
        "--batch_size", type=int, default=None,
        help="Override batch size from config",
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override number of epochs from config",
    )
    parser.add_argument(
        "--lr", type=float, default=None,
        help="Override learning rate from config",
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to checkpoint to resume training from",
    )
    parser.add_argument(
        "--no_amp", action="store_true",
        help="Disable mixed-precision training",
    )
    parser.add_argument(
        "--workers", type=int, default=0,
        help="Number of DataLoader worker processes (0 = safe on Windows)",
    )
    parser.add_argument(
        "--slices", type=int, default=20,
        help="Number of 2D slices to extract per 3D volume (default 20)",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # ── Build config ─────────────────────────────────────────────────────
    if args.mode == "baseline":
        cfg = get_baseline_config()
        is_multimodal = False
    elif args.mode == "multimodal":
        cfg = get_multimodal_config(fusion="concat")
        is_multimodal = True
    elif args.mode == "multimodal_ca":
        cfg = get_multimodal_config(fusion="cross_attention")
        is_multimodal = True
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    # Override config with CLI arguments
    if args.batch_size: cfg.train.batch_size    = args.batch_size
    if args.epochs:     cfg.train.num_epochs     = args.epochs
    if args.lr:         cfg.train.learning_rate  = args.lr
    if args.no_amp:     cfg.train.use_amp        = False
    cfg.data.num_workers = args.workers

    # ── Reproducibility ───────────────────────────────────────────────────
    set_seed(cfg.train.seed)
    device = get_device(cfg.device)

    # ── Logger ────────────────────────────────────────────────────────────
    logger = Logger(
        experiment_name=cfg.experiment_name,
        log_dir=cfg.paths.log_dir,
        use_tensorboard=True,
    )
    logger.info(f"Experiment: {cfg.experiment_name}")
    logger.info(f"Mode: {args.mode} | Device: {device}")

    # ── Build slice manifest ───────────────────────────────────────────────
    logger.info("Building slice manifest ...")
    all_records = build_manifest(
        images_root=cfg.paths.images_root,
        text_root=cfg.paths.text_root,
        slices_per_volume=args.slices,
    )

    if not all_records:
        logger.error("No data found! Check dataset paths in config.")
        sys.exit(1)

    # ── Patient-level split ───────────────────────────────────────────────
    train_manifest, val_manifest, test_manifest = split_manifest(
        all_records,
        train_ratio=cfg.data.train_ratio,
        val_ratio=cfg.data.val_ratio,
        seed=cfg.data.split_seed,
    )

    logger.info(
        f"Slices -> Train={len(train_manifest)} | "
        f"Val={len(val_manifest)} | Test={len(test_manifest)}"
    )

    if len(train_manifest) == 0:
        logger.error("Empty training manifest! Check data paths.")
        sys.exit(1)

    # ── Build data loaders ────────────────────────────────────────────────
    if is_multimodal:
        train_loader, val_loader, test_loader = build_multimodal_loaders(
            train_manifest, val_manifest, test_manifest,
            image_size=cfg.data.image_size,
            batch_size=cfg.train.batch_size,
            num_workers=cfg.data.num_workers,
            pin_memory=cfg.data.pin_memory,
        )
    else:
        train_loader, val_loader, test_loader = build_baseline_loaders(
            train_manifest, val_manifest, test_manifest,
            image_size=cfg.data.image_size,
            batch_size=cfg.train.batch_size,
            num_workers=cfg.data.num_workers,
            pin_memory=cfg.data.pin_memory,
        )

    # ── Build model ───────────────────────────────────────────────────────
    logger.info(f"Building model: mode={args.mode}")
    if is_multimodal:
        model = MultimodalUNet(
            encoder_name=cfg.model.encoder_name,
            encoder_weights=cfg.model.encoder_weights,
            in_channels=cfg.data.in_channels,
            num_classes=cfg.model.num_classes,
            text_embed_dim=768,        # pre-computed CLIP embedding dim
            fusion_type=cfg.model.fusion_type,
            attn_heads=cfg.model.attn_heads,
            decoder_dropout=cfg.model.decoder_dropout,
        )
    else:
        model = BaselineUNet(
            encoder_name=cfg.model.encoder_name,
            encoder_weights=cfg.model.encoder_weights,
            in_channels=cfg.data.in_channels,
            num_classes=cfg.model.num_classes,
            decoder_dropout=cfg.model.decoder_dropout,
        )

    # ── Trainer ───────────────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        logger=logger,
        cfg_train=cfg.train,
        cfg_eval=cfg.eval,
        checkpoint_dir=cfg.paths.checkpoint_dir,
        experiment_name=cfg.experiment_name,
        is_multimodal=is_multimodal,
        resume_path=args.resume,
    )

    # ── Train ─────────────────────────────────────────────────────────────
    history = trainer.fit()

    # ── Save training curves ──────────────────────────────────────────────
    curve_path = os.path.join(
        cfg.paths.plot_dir, f"{cfg.experiment_name}_training_curves.png"
    )
    plot_training_curves(
        train_history=history["train"],
        val_history=history["val"],
        save_path=curve_path,
        title=f"Training Curves - {cfg.experiment_name}",
    )

    # ── Final test evaluation ─────────────────────────────────────────────
    logger.info("Running final test evaluation ...")
    from evaluation.evaluator import Evaluator

    # Load best checkpoint for test evaluation
    best_ckpt = os.path.join(
        cfg.paths.checkpoint_dir, f"{cfg.experiment_name}_best.pth"
    )
    if os.path.isfile(best_ckpt):
        state = torch.load(best_ckpt, map_location=device)
        model.load_state_dict(state["model_state"])
        logger.info(f"Loaded best checkpoint: {best_ckpt}")

    evaluator = Evaluator(
        model=model,
        dataloader=test_loader,
        device=device,
        threshold=cfg.eval.threshold,
        is_multimodal=is_multimodal,
        save_dir=cfg.paths.pred_dir,
        experiment_name=cfg.experiment_name,
    )
    test_metrics = evaluator.evaluate(compute_hd=True, save_visuals=True)

    logger.info("Training and evaluation complete!")
    print("\nFinal Test Metrics:")
    for k, v in test_metrics.items():
        print(f"  {k:20s}: {v:.4f}")


if __name__ == "__main__":
    main()
