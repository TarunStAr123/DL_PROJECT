"""
configs/config.py
=================
Central configuration file for the Text-Guided Brain Tumor Segmentation project.
Uses Python dataclasses for clean, type-safe configuration management.

Author: Research Team
Project: Text-Guided Brain Tumor Segmentation using Vision Language Models
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Path Configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PathConfig:
    """All filesystem paths for the project."""

    # Root of the DL_PROJECT folder (two levels up from this file)
    project_root: str = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..")
    )

    # ── Dataset paths ──────────────────────────────────────────────────────
    images_root: str = os.path.join(project_root, "IMAGES_BRATS", "FLAIR_BRATS2020_split")
    text_root:   str = os.path.join(project_root, "TEXT_BRATS",   "TextBraTSData")

    # train / val split folders (images + masks live here)
    train_img_dir:  str = os.path.join(images_root, "train", "images")
    train_mask_dir: str = os.path.join(images_root, "train", "masks")
    val_img_dir:    str = os.path.join(images_root, "val",   "images")
    val_mask_dir:   str = os.path.join(images_root, "val",   "masks")

    # ── Output paths ───────────────────────────────────────────────────────
    output_root:   str = os.path.join(os.path.dirname(__file__), "..", "outputs")
    checkpoint_dir: str = os.path.join(output_root, "checkpoints")
    log_dir:        str = os.path.join(output_root, "logs")
    plot_dir:       str = os.path.join(output_root, "plots")
    pred_dir:       str = os.path.join(output_root, "predictions")

    def __post_init__(self):
        """Create output directories if they don't exist."""
        for d in [self.checkpoint_dir, self.log_dir, self.plot_dir, self.pred_dir]:
            os.makedirs(d, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Data Configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DataConfig:
    """Dataset and preprocessing settings."""

    # Image dimensions after resizing (H, W)
    image_size: Tuple[int, int] = (256, 256)

    # Number of channels in each .npy image file
    # The stored arrays are already 3-channel (H, W, 3)
    in_channels: int = 3

    # Pixel-wise normalisation parameters (ImageNet stats work well for transfer)
    normalize_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalize_std:  Tuple[float, float, float] = (0.229, 0.224, 0.225)

    # Patient-level split ratios (must sum to 1.0)
    train_ratio: float = 0.70
    val_ratio:   float = 0.15
    test_ratio:  float = 0.15

    # Random seed for reproducible patient-level splits
    split_seed: int = 42

    # DataLoader workers
    num_workers: int = 4
    pin_memory:  bool = True

    # Maximum CLIP token length
    max_text_length: int = 77   # CLIP standard

    # Whether to use augmentation during training
    use_augmentation: bool = True

    # Minimum fraction of tumour pixels per slice to include it in training
    # (0.0 = keep all slices, >0 filters out background-only slices)
    min_tumor_fraction: float = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Model Configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ModelConfig:
    """Architecture hyperparameters."""

    # UNet encoder backbone (from segmentation_models_pytorch)
    encoder_name:    str = "resnet34"
    encoder_weights: str = "imagenet"   # pre-trained weights
    num_classes:     int = 1            # binary segmentation

    # CLIP model variant  (open_clip_torch)
    clip_model_name: str = "ViT-B-32"
    clip_pretrained: str = "openai"

    # Text embedding dimension produced by CLIP
    text_embed_dim: int = 512

    # Fusion strategy: "concat" | "cross_attention"
    fusion_type: str = "concat"

    # Number of attention heads for cross-attention fusion
    attn_heads: int = 8

    # Decoder channels for UNet (default smp sequence)
    decoder_channels: Tuple[int, ...] = (256, 128, 64, 32, 16)

    # Dropout rate in the decoder
    decoder_dropout: float = 0.1


# ─────────────────────────────────────────────────────────────────────────────
# Training Configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TrainConfig:
    """Training loop hyperparameters."""

    # ── Optimiser ──────────────────────────────────────────────────────────
    learning_rate:   float = 1e-4
    weight_decay:    float = 1e-5
    betas:           Tuple[float, float] = (0.9, 0.999)

    # ── Scheduler ──────────────────────────────────────────────────────────
    scheduler:       str   = "cosine"   # "cosine" | "step" | "plateau"
    scheduler_t_max: int   = 50         # for cosine annealing

    # ── Loss ───────────────────────────────────────────────────────────────
    dice_weight: float = 0.5
    bce_weight:  float = 0.5

    # ── Batch & Epochs ─────────────────────────────────────────────────────
    batch_size: int = 16
    num_epochs: int = 50

    # ── Mixed precision ────────────────────────────────────────────────────
    use_amp: bool = True

    # ── Early stopping ─────────────────────────────────────────────────────
    patience:      int  = 10
    min_delta:     float = 1e-4

    # ── Checkpointing ──────────────────────────────────────────────────────
    save_every_n_epochs: int  = 5
    keep_top_k:          int  = 3   # keep best k checkpoints

    # ── Reproducibility ────────────────────────────────────────────────────
    seed: int = 42

    # ── Gradient clipping ──────────────────────────────────────────────────
    grad_clip_norm: float = 1.0

    # ── Logging ────────────────────────────────────────────────────────────
    log_every_n_steps: int = 10


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation Configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EvalConfig:
    """Evaluation and metric settings."""

    # Threshold for converting sigmoid output to binary mask
    threshold: float = 0.5

    # Hausdorff distance percentile (95th is standard in medical imaging)
    hausdorff_percentile: int = 95

    # Number of samples to visualise per evaluation run
    num_vis_samples: int = 8

    # t-SNE parameters
    tsne_perplexity:    int = 30
    tsne_n_iter:        int = 1000
    tsne_random_state:  int = 42


# ─────────────────────────────────────────────────────────────────────────────
# Master Config (composition of all sub-configs)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Config:
    """
    Master configuration object.

    Usage
    -----
    >>> from configs.config import Config
    >>> cfg = Config()
    >>> print(cfg.train.batch_size)
    """

    paths: PathConfig  = field(default_factory=PathConfig)
    data:  DataConfig  = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval:  EvalConfig  = field(default_factory=EvalConfig)

    # Experiment name tag (used for checkpoint filenames and TensorBoard)
    experiment_name: str = "baseline_unet"

    # Device: "cuda" | "cpu" | "auto"
    device: str = "auto"

    def __post_init__(self):
        # Re-instantiate sub-configs when they are passed as dicts (e.g. from YAML)
        if isinstance(self.paths, dict):
            self.paths = PathConfig(**self.paths)
        if isinstance(self.data, dict):
            self.data = DataConfig(**self.data)
        if isinstance(self.model, dict):
            self.model = ModelConfig(**self.model)
        if isinstance(self.train, dict):
            self.train = TrainConfig(**self.train)
        if isinstance(self.eval, dict):
            self.eval = EvalConfig(**self.eval)

    def to_dict(self) -> dict:
        """Serialise config to plain dict (for logging)."""
        import dataclasses
        return dataclasses.asdict(self)


# ─────────────────────────────────────────────────────────────────────────────
# Convenience factories
# ─────────────────────────────────────────────────────────────────────────────

def get_baseline_config() -> Config:
    """Return config for the image-only baseline UNet."""
    cfg = Config()
    cfg.experiment_name = "baseline_unet"
    cfg.model.fusion_type = "none"   # no text
    return cfg


def get_multimodal_config(fusion: str = "concat") -> Config:
    """
    Return config for the multimodal text-guided UNet.

    Parameters
    ----------
    fusion : str
        "concat" or "cross_attention"
    """
    cfg = Config()
    cfg.experiment_name = f"multimodal_unet_{fusion}"
    cfg.model.fusion_type = fusion
    return cfg


if __name__ == "__main__":
    cfg = Config()
    print("=== Default Config ===")
    import json, dataclasses
    print(json.dumps(dataclasses.asdict(cfg), indent=2))
