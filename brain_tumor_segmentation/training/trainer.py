"""
training/trainer.py
===================
Unified training engine supporting:
  - Baseline (image-only) UNet
  - Multimodal (image + text) UNet

Features
--------
- Mixed-precision training (torch.cuda.amp)
- Gradient clipping
- Early stopping
- Checkpoint saving (best + periodic)
- TensorBoard + file logging
- Resume-from-checkpoint support

Author: Research Team
"""

import os
import time
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from evaluation.metrics import compute_all_metrics
from models.losses import CombinedLoss
from utils.logger import Logger


class EarlyStopping:
    """Stop training when a monitored metric stops improving."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4, mode: str = "max"):
        self.patience  = patience
        self.min_delta = min_delta
        self.mode      = mode
        self.best      = -float("inf") if mode == "max" else float("inf")
        self.counter   = 0
        self.triggered = False

    def step(self, value: float) -> bool:
        """Returns True if training should stop."""
        improved = (
            value > self.best + self.min_delta if self.mode == "max"
            else value < self.best - self.min_delta
        )
        if improved:
            self.best    = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.triggered = True
        return self.triggered


class Trainer:
    """
    General-purpose trainer for baseline and multimodal segmentation models.

    Parameters
    ----------
    model          : nn.Module        The segmentation model
    train_loader   : DataLoader
    val_loader     : DataLoader
    device         : torch.device
    logger         : Logger
    cfg_train      : TrainConfig      From configs/config.py
    cfg_eval       : EvalConfig       From configs/config.py
    checkpoint_dir : str              Where to save checkpoints
    experiment_name: str              Prefix for checkpoint filenames
    is_multimodal  : bool             Whether the model expects text_tokens
    resume_path    : str | None       Path to .pth to resume from
    """

    def __init__(
        self,
        model:           nn.Module,
        train_loader:    DataLoader,
        val_loader:      DataLoader,
        device:          torch.device,
        logger:          Logger,
        cfg_train,
        cfg_eval,
        checkpoint_dir:  str,
        experiment_name: str  = "experiment",
        is_multimodal:   bool = False,
        resume_path:     Optional[str] = None,
    ) -> None:
        self.model          = model.to(device)
        self.train_loader   = train_loader
        self.val_loader     = val_loader
        self.device         = device
        self.logger         = logger
        self.cfg_train      = cfg_train
        self.cfg_eval       = cfg_eval
        self.checkpoint_dir = checkpoint_dir
        self.experiment_name = experiment_name
        self.is_multimodal  = is_multimodal

        # ── Loss ─────────────────────────────────────────────────────────
        self.criterion = CombinedLoss(
            dice_weight=cfg_train.dice_weight,
            bce_weight=cfg_train.bce_weight,
        )

        # ── Optimiser ────────────────────────────────────────────────────
        self.optimizer = AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=cfg_train.learning_rate,
            weight_decay=cfg_train.weight_decay,
            betas=cfg_train.betas,
        )

        # ── LR scheduler ─────────────────────────────────────────────────
        if cfg_train.scheduler == "cosine":
            self.scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=cfg_train.scheduler_t_max,
                eta_min=1e-6,
            )
        elif cfg_train.scheduler == "plateau":
            self.scheduler = ReduceLROnPlateau(
                self.optimizer, mode="max", patience=5, factor=0.5
            )
        else:
            self.scheduler = StepLR(self.optimizer, step_size=10, gamma=0.5)

        # ── Mixed precision ───────────────────────────────────────────────
        self.use_amp = cfg_train.use_amp and device.type == "cuda"
        self.scaler  = GradScaler(enabled=self.use_amp)

        # ── Early stopping ────────────────────────────────────────────────
        self.early_stop = EarlyStopping(
            patience=cfg_train.patience,
            min_delta=cfg_train.min_delta,
            mode="max",   # monitor Dice (higher = better)
        )

        # ── State ─────────────────────────────────────────────────────────
        self.start_epoch   = 0
        self.best_dice     = 0.0
        self.history: Dict = {"train": [], "val": []}

        # ── Resume ────────────────────────────────────────────────────────
        if resume_path and os.path.isfile(resume_path):
            self._load_checkpoint(resume_path)

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def fit(self) -> Dict:
        """
        Run the full training loop for cfg_train.num_epochs epochs.

        Returns
        -------
        dict  training history {"train": [...], "val": [...]}
        """
        logger = self.logger
        logger.info(f"Starting training: {self.experiment_name}")
        logger.info(f"Device={self.device} | AMP={self.use_amp} | "
                    f"Epochs={self.cfg_train.num_epochs}")

        for epoch in range(self.start_epoch, self.cfg_train.num_epochs):
            t0 = time.time()

            # ── Training pass ─────────────────────────────────────────
            train_metrics = self._train_one_epoch(epoch)
            self.history["train"].append(train_metrics)
            logger.log_epoch(epoch, train_metrics, prefix="train")

            # ── Validation pass ───────────────────────────────────────
            val_metrics = self._validate(epoch)
            self.history["val"].append(val_metrics)
            logger.log_epoch(epoch, val_metrics, prefix="val")

            # ── LR scheduler step ─────────────────────────────────────
            if isinstance(self.scheduler, ReduceLROnPlateau):
                self.scheduler.step(val_metrics["dice"])
            else:
                self.scheduler.step()

            current_lr = self.optimizer.param_groups[0]["lr"]
            logger.log_scalar("lr", current_lr, epoch)

            # ── Checkpoint ────────────────────────────────────────────
            is_best = val_metrics["dice"] > self.best_dice
            if is_best:
                self.best_dice = val_metrics["dice"]
                self._save_checkpoint(epoch, val_metrics, is_best=True)
                logger.info(f"  [BEST] New best Dice: {self.best_dice:.4f}")

            if (epoch + 1) % self.cfg_train.save_every_n_epochs == 0:
                self._save_checkpoint(epoch, val_metrics, is_best=False)

            elapsed = time.time() - t0
            logger.info(f"  Epoch time: {elapsed:.1f}s | LR: {current_lr:.2e}")

            # ── Early stopping ────────────────────────────────────────
            if self.early_stop.step(val_metrics["dice"]):
                logger.info(
                    f"Early stopping triggered at epoch {epoch} "
                    f"(patience={self.cfg_train.patience})."
                )
                break

        logger.info(f"Training complete. Best Val Dice: {self.best_dice:.4f}")
        logger.close()
        return self.history

    # ─────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _train_one_epoch(self, epoch: int) -> Dict[str, float]:
        """Run one full training epoch and return aggregated metrics."""
        self.model.train()

        total_loss = 0.0
        total_dice = 0.0
        total_iou  = 0.0
        n_batches  = 0

        pbar = tqdm(
            self.train_loader,
            desc=f"[Train] Epoch {epoch:04d}",
            leave=False,
            dynamic_ncols=True,
        )

        for batch in pbar:
            images  = batch["image"].to(self.device, non_blocking=True)  # (B,3,H,W)
            masks   = batch["mask"].to(self.device, non_blocking=True)    # (B,1,H,W)

            self.optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=self.use_amp):
                if self.is_multimodal:
                    text_embed = batch["text_embed"].to(self.device, non_blocking=True)
                    logits = self.model(images, text_embed)
                else:
                    logits = self.model(images)

                loss = self.criterion(logits, masks)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.cfg_train.grad_clip_norm
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # Compute metrics (no grad needed)
            with torch.no_grad():
                dice = _dice_metric(logits, masks)
                iou  = _iou_metric(logits, masks)

            total_loss += loss.item()
            total_dice += dice
            total_iou  += iou
            n_batches  += 1

            pbar.set_postfix(loss=f"{loss.item():.4f}", dice=f"{dice:.4f}")

        n = max(n_batches, 1)
        return {
            "loss": total_loss / n,
            "dice": total_dice / n,
            "iou":  total_iou  / n,
        }

    @torch.no_grad()
    def _validate(self, epoch: int) -> Dict[str, float]:
        """Run one validation pass and return aggregated metrics."""
        self.model.eval()

        total_loss = 0.0
        total_dice = 0.0
        total_iou  = 0.0
        total_prec = 0.0
        total_rec  = 0.0
        n_batches  = 0

        pbar = tqdm(
            self.val_loader,
            desc=f"[Val]   Epoch {epoch:04d}",
            leave=False,
            dynamic_ncols=True,
        )

        for batch in pbar:
            images = batch["image"].to(self.device, non_blocking=True)
            masks  = batch["mask"].to(self.device, non_blocking=True)

            if self.is_multimodal:
                text_embed = batch["text_embed"].to(self.device, non_blocking=True)
                logits = self.model(images, text_embed)
            else:
                logits = self.model(images)

            loss = self.criterion(logits, masks)
            all_m = compute_all_metrics(
                logits, masks,
                threshold=self.cfg_eval.threshold,
                compute_hd=False,   # skip slow HD during training
            )

            total_loss += loss.item()
            total_dice += all_m["dice"]
            total_iou  += all_m["iou"]
            total_prec += all_m["precision"]
            total_rec  += all_m["recall"]
            n_batches  += 1

            pbar.set_postfix(dice=f"{all_m['dice']:.4f}")

        n = max(n_batches, 1)
        return {
            "loss":      total_loss / n,
            "dice":      total_dice / n,
            "iou":       total_iou  / n,
            "precision": total_prec / n,
            "recall":    total_rec  / n,
        }

    def _save_checkpoint(
        self,
        epoch:   int,
        metrics: Dict[str, float],
        is_best: bool = False,
    ) -> None:
        """Save model checkpoint to disk."""
        state = {
            "epoch":          epoch,
            "model_state":    self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scaler_state":   self.scaler.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "best_dice":      self.best_dice,
            "metrics":        metrics,
            "experiment":     self.experiment_name,
        }

        if is_best:
            path = os.path.join(
                self.checkpoint_dir, f"{self.experiment_name}_best.pth"
            )
        else:
            path = os.path.join(
                self.checkpoint_dir,
                f"{self.experiment_name}_epoch{epoch:04d}.pth",
            )

        torch.save(state, path)
        self.logger.info(f"  Saved checkpoint -> {os.path.basename(path)}")

    def _load_checkpoint(self, path: str) -> None:
        """Load model + optimiser state from a checkpoint file."""
        self.logger.info(f"Resuming from checkpoint: {path}")
        state = torch.load(path, map_location=self.device)

        self.model.load_state_dict(state["model_state"])
        self.optimizer.load_state_dict(state["optimizer_state"])
        self.scaler.load_state_dict(state["scaler_state"])
        self.scheduler.load_state_dict(state["scheduler_state"])
        self.start_epoch = state["epoch"] + 1
        self.best_dice   = state.get("best_dice", 0.0)

        self.logger.info(
            f"Resumed from epoch {state['epoch']}  |  best_dice={self.best_dice:.4f}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Fast in-loop metric helpers (avoid full compute_all_metrics overhead)
# ─────────────────────────────────────────────────────────────────────────────

def _dice_metric(logits: torch.Tensor, targets: torch.Tensor, smooth=1e-6) -> float:
    probs  = torch.sigmoid(logits)
    binary = (probs > 0.5).float()
    b_flat = binary.view(binary.size(0), -1)
    t_flat = targets.view(targets.size(0), -1)
    inter  = (b_flat * t_flat).sum(1)
    union  = b_flat.sum(1) + t_flat.sum(1)
    return ((2 * inter + smooth) / (union + smooth)).mean().item()


def _iou_metric(logits: torch.Tensor, targets: torch.Tensor, smooth=1e-6) -> float:
    probs  = torch.sigmoid(logits)
    binary = (probs > 0.5).float()
    b_flat = binary.view(binary.size(0), -1)
    t_flat = targets.view(targets.size(0), -1)
    inter  = (b_flat * t_flat).sum(1)
    union  = b_flat.sum(1) + t_flat.sum(1) - inter
    return ((inter + smooth) / (union + smooth)).mean().item()
