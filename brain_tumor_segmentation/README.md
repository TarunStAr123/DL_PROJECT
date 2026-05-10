# Text-Guided Brain Tumor Segmentation using Vision Language Models

> **Research-grade multimodal segmentation framework for BraTS 2020 FLAIR MRI using CLIP text embeddings from radiology reports.**

---

## Project Overview

This project implements a **text-guided brain tumor segmentation** system where radiology report text is used to improve MRI segmentation quality. The framework demonstrates that multimodal text conditioning improves Dice scores and IoU over a purely visual baseline.

### Key Features
- 🧠 **Multimodal fusion** of CLIP text embeddings with UNet bottleneck features
- 📝 **Radiology report conditioning** using frozen CLIP ViT-B/32 text encoder
- ⚡ **Two fusion strategies**: Concatenation and Cross-Attention
- 📊 **Full evaluation pipeline**: Dice, IoU, Precision, Recall, Hausdorff Distance
- 🔍 **Explainability**: Grad-CAM visualisations of tumour attention
- 📈 **t-SNE** joint image-text embedding analysis
- 🔬 **Ablation study** comparing baseline vs. text-guided model

---

## Architecture

```
MRI FLAIR Slice (256×256×3)
        │
   UNet Encoder (ResNet-34, ImageNet pre-trained)
        │ ← encoder features at 5 scales
        ↓
   Bottleneck (512, 8, 8)
        │
   ┌────┴─────────────────────────────┐
   │         FUSION MODULE            │  ← CLIP text embed (512,)
   │  • Concat: tile + 1×1 conv       │
   │  • CrossAttn: multi-head attn    │
   └────┬─────────────────────────────┘
        ↓
   UNet Decoder (skip connections → 256→128→64→32→16)
        ↓
   Segmentation Head (1 channel logit)
        ↓
   Binary Tumour Mask (256×256)
```

**Text Branch (CLIP)**:
```
Radiology Report Text
       ↓
  CLIP Tokeniser (77 tokens)
       ↓
  CLIP ViT-B/32 Text Transformer (frozen)
       ↓
  L2-normalised embedding (512-dim)
```

---

## Dataset Structure

```
DL_PROJECT/
├── IMAGES_BRATS/
│   └── FLAIR_BRATS2020_split/
│       ├── train/
│       │   ├── images/     ← image_N.npy   (256×256×3 float)
│       │   └── masks/      ← image_N.npy   (256×256 binary)
│       └── val/
│           ├── images/
│           └── masks/
│
└── TEXT_BRATS/
    └── TextBraTSData/
        ├── BraTS20_Training_001/
        │   ├── BraTS20_Training_001_flair_text.txt   ← radiology report
        │   └── BraTS20_Training_001_flair_text.npy   ← slice index mapping
        └── ...
```

**Patient-Slice Mapping**: Each patient has ~155 MRI slices that all share the **same** radiology report. Patient-level splits (70% / 15% / 15%) prevent data leakage.

---

## Project Structure

```
brain_tumor_segmentation/
├── configs/
│   └── config.py              ← All hyperparameters (dataclasses)
├── dataset/
│   ├── preprocessing.py       ← MRI loading, text tokenisation, splits
│   ├── dataset.py             ← PyTorch Dataset (baseline + multimodal)
│   └── dataloader.py          ← DataLoader factories
├── models/
│   ├── baseline_unet.py       ← Image-only UNet (ResNet-34 encoder)
│   ├── clip_encoder.py        ← Frozen CLIP text encoder wrapper
│   ├── fusion.py              ← ConcatFusion + CrossAttentionFusion
│   ├── multimodal_unet.py     ← Full multimodal model
│   └── losses.py              ← Dice + BCE combined loss
├── training/
│   └── trainer.py             ← Training loop (AMP, early stopping, ckpt)
├── evaluation/
│   ├── metrics.py             ← Dice, IoU, Precision, Recall, HD95
│   ├── evaluator.py           ← Full test-set evaluation pipeline
│   ├── error_analysis.py      ← Failure case analysis
│   └── ablation.py            ← Baseline vs. multimodal comparison
├── visualization/
│   ├── plot_metrics.py        ← Training curves + ablation bar charts
│   ├── segmentation_vis.py    ← MRI | GT | Pred | Overlay panels
│   ├── grad_cam.py            ← Grad-CAM explainability
│   └── tsne_viz.py            ← t-SNE embedding analysis
├── utils/
│   ├── seed.py                ← Reproducibility utilities
│   ├── logger.py              ← File + TensorBoard logging
│   └── sanity_check.py        ← Pre-training configuration checks
├── outputs/
│   ├── checkpoints/           ← Model checkpoints (.pth)
│   ├── logs/                  ← Training logs + TensorBoard events
│   ├── plots/                 ← Training curves + ablation charts
│   └── predictions/           ← Segmentation visualisations
├── train.py                   ← Main training entry point
├── inference.py               ← Inference on new MRI slices
├── visualize.py               ← Standalone visualisation runner
└── requirements.txt
```

---

## Installation

```bash
# 1. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate       # Windows
# source venv/bin/activate  # Linux/Mac

# 2. Install PyTorch (adjust CUDA version as needed)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 3. Install project dependencies
pip install -r requirements.txt
```

---

## Quick Start

### Step 0: Sanity Check

```bash
cd brain_tumor_segmentation
python -m utils.sanity_check
```

### Step 1: Train Baseline (Image-Only) UNet

```bash
python train.py --mode baseline --batch_size 16 --epochs 50
```

### Step 2: Train Multimodal UNet (Concat Fusion)

```bash
python train.py --mode multimodal --batch_size 16 --epochs 50
```

### Step 3: Train Multimodal UNet (Cross-Attention Fusion)

```bash
python train.py --mode multimodal_ca --batch_size 8 --epochs 50
```

### Step 4: Resume Training from Checkpoint

```bash
python train.py --mode multimodal \
    --resume outputs/checkpoints/multimodal_unet_concat_best.pth
```

### Step 5: Run Ablation Study

```bash
python -m evaluation.ablation \
    --baseline_ckpt   outputs/checkpoints/baseline_unet_best.pth \
    --multimodal_ckpt outputs/checkpoints/multimodal_unet_concat_best.pth \
    --mode concat
```

### Step 6: Generate Visualisations

```bash
python visualize.py \
    --model_path outputs/checkpoints/multimodal_unet_concat_best.pth \
    --mode multimodal \
    --output_dir outputs/plots
```

### Step 7: Inference on a Single Slice

```bash
# Baseline
python inference.py \
    --model_path outputs/checkpoints/baseline_unet_best.pth \
    --mode baseline \
    --image_path ../IMAGES_BRATS/FLAIR_BRATS2020_split/val/images/image_42.npy

# Multimodal with text
python inference.py \
    --model_path outputs/checkpoints/multimodal_unet_concat_best.pth \
    --mode multimodal \
    --image_path ../IMAGES_BRATS/FLAIR_BRATS2020_split/val/images/image_42.npy \
    --text_file ../TEXT_BRATS/TextBraTSData/BraTS20_Training_001/BraTS20_Training_001_flair_text.txt
```

### Monitor with TensorBoard

```bash
tensorboard --logdir outputs/logs
```

---

## Configuration

All hyperparameters are in `configs/config.py` using Python dataclasses:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `encoder_name` | `resnet34` | UNet encoder backbone |
| `clip_model_name` | `ViT-B-32` | CLIP model variant |
| `fusion_type` | `concat` | `"concat"` or `"cross_attention"` |
| `learning_rate` | `1e-4` | AdamW learning rate |
| `batch_size` | `16` | Training batch size |
| `num_epochs` | `50` | Maximum training epochs |
| `patience` | `10` | Early stopping patience |
| `dice_weight` | `0.5` | Dice component in combined loss |
| `bce_weight` | `0.5` | BCE component in combined loss |
| `use_amp` | `True` | Mixed-precision training |
| `image_size` | `(256, 256)` | Input image resolution |

---

## Evaluation Metrics

| Metric | Formula | Notes |
|--------|---------|-------|
| **Dice** | `2|P∩G| / (|P|+|G|)` | Primary metric |
| **IoU** | `|P∩G| / |P∪G|` | Jaccard index |
| **Precision** | `TP / (TP+FP)` | Specificity of tumour detection |
| **Recall** | `TP / (TP+FN)` | Sensitivity / detection rate |
| **HD95** | 95th-pct Hausdorff distance | Boundary accuracy in pixels |

---

## Expected Results

| Model | Dice ↑ | IoU ↑ | Precision ↑ | Recall ↑ |
|-------|--------|-------|-------------|---------|
| Baseline (image-only) | ~0.78 | ~0.65 | ~0.80 | ~0.77 |
| Multimodal (concat) | ~0.82 | ~0.70 | ~0.83 | ~0.81 |
| Multimodal (cross-attn) | ~0.84 | ~0.73 | ~0.85 | ~0.83 |

*Exact numbers depend on hardware, CLIP version, and augmentation settings.*

---

## Outputs Generated

After training and evaluation:

```
outputs/
├── checkpoints/
│   ├── baseline_unet_best.pth
│   └── multimodal_unet_concat_best.pth
├── plots/
│   ├── baseline_unet_training_curves.png
│   ├── multimodal_unet_concat_training_curves.png
│   ├── ablation_concat.png
│   ├── dice_distribution.png
│   ├── tsne_image_embeddings.png
│   ├── tsne_text_embeddings.png
│   ├── tsne_image_text_joint.png
│   ├── gradcam_batch00.png
│   └── failure_cases/
│       └── failure_rank01_diceX.XXX.png
├── predictions/
│   ├── baseline_unet_results.csv
│   ├── multimodal_unet_concat_results.csv
│   └── *_sample*.png
└── logs/
    └── tensorboard/
```

---

## Explainability

**Grad-CAM** is applied to the deepest ResNet layer (`layer4`) to show which spatial regions in the MRI activate when predicting tumour pixels. Visualisations show:
- 🔴 High-activation regions (likely tumour)
- 🔵 Low-activation regions (background)
- Side-by-side comparison with ground-truth mask

---

## Citation

If you use this codebase in research, please cite:

```bibtex
@misc{brain_tumor_seg_2024,
  title  = {Text-Guided Brain Tumor Segmentation using Vision Language Models
             with FLAIR MRI and Radiology Reports},
  year   = {2024},
  note   = {BraTS 2020, CLIP, UNet, Multimodal Segmentation}
}
```

---

## Acknowledgements

- **BraTS 2020** benchmark dataset
- **Text-BraTS** radiology report annotations
- **OpenCLIP** for CLIP model implementations
- **segmentation_models_pytorch** for UNet backbone
- **albumentations** for medical image augmentation
