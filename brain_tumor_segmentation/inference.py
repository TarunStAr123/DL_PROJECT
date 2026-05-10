"""
inference.py
============
Inference script – run a trained model on new MRI slices or a test folder.

Usage
-----
# Baseline model inference on a single .npy file
python inference.py \
    --model_path outputs/checkpoints/baseline_unet_best.pth \
    --mode baseline \
    --image_path path/to/image_42.npy \
    --output_dir outputs/predictions

# Multimodal inference with a text report
python inference.py \
    --model_path outputs/checkpoints/multimodal_unet_concat_best.pth \
    --mode multimodal \
    --image_path path/to/image_42.npy \
    --text "The lesion area is in the right frontal lobe …" \
    --output_dir outputs/predictions

Author: Research Team
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset.preprocessing import (
    TextPreprocessor,
    get_val_transforms,
    load_mri_slice,
)
from models.baseline_unet import BaselineUNet
from models.multimodal_unet import MultimodalUNet
from utils.seed import get_device


def parse_args():
    parser = argparse.ArgumentParser(description="Brain Tumor Segmentation Inference")
    parser.add_argument("--model_path",  type=str, required=True)
    parser.add_argument("--mode",        type=str, default="baseline",
                        choices=["baseline", "multimodal", "multimodal_ca"])
    parser.add_argument("--image_path",  type=str, required=True,
                        help="Path to .npy MRI slice file")
    parser.add_argument("--text",        type=str, default=None,
                        help="Radiology report text (for multimodal mode)")
    parser.add_argument("--text_file",   type=str, default=None,
                        help="Path to .txt report file (alternative to --text)")
    parser.add_argument("--output_dir",  type=str, default="outputs/predictions")
    parser.add_argument("--threshold",   type=float, default=0.5)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = get_device("auto")

    # ── Load model ────────────────────────────────────────────────────────
    is_multimodal = args.mode in ["multimodal", "multimodal_ca"]
    fusion = "cross_attention" if args.mode == "multimodal_ca" else "concat"

    if is_multimodal:
        model = MultimodalUNet(
            encoder_name="resnet34",
            encoder_weights=None,
            fusion_type=fusion,
            freeze_clip=True,
        )
    else:
        model = BaselineUNet(
            encoder_name="resnet34",
            encoder_weights=None,
        )

    state = torch.load(args.model_path, map_location=device)
    model.load_state_dict(state["model_state"])
    model = model.to(device).eval()
    print(f"Loaded model from {args.model_path}")

    # ── Load and preprocess image ─────────────────────────────────────────
    image_np = load_mri_slice(args.image_path)           # (H, W, 3) uint8
    transforms = get_val_transforms(image_size=(256, 256))
    transformed = transforms(image=image_np, mask=np.zeros(image_np.shape[:2], dtype=np.uint8))
    image_t = transformed["image"].unsqueeze(0).to(device)   # (1, 3, H, W)

    # ── Load text ─────────────────────────────────────────────────────────
    if is_multimodal:
        if args.text:
            report_text = args.text
        elif args.text_file and os.path.isfile(args.text_file):
            with open(args.text_file, "r", encoding="utf-8") as f:
                report_text = f.read().strip()
        else:
            report_text = "brain mri flair scan showing lesion in frontal lobe"
            print("[WARNING] No text provided. Using generic fallback text.")

        text_proc  = TextPreprocessor()
        text_tokens = text_proc.process(report_text).to(device)   # (1, 77)

    # ── Inference ─────────────────────────────────────────────────────────
    with torch.no_grad():
        if is_multimodal:
            logits = model(image_t, text_tokens)
        else:
            logits = model(image_t)

    prob = torch.sigmoid(logits).squeeze().cpu().numpy()   # (H, W)
    mask = (prob > args.threshold).astype(np.uint8)

    # ── Visualise and save ────────────────────────────────────────────────
    MEAN = np.array([0.485, 0.456, 0.406])
    STD  = np.array([0.229, 0.224, 0.225])
    img_vis = image_t.squeeze().cpu().numpy().transpose(1, 2, 0)
    img_vis = np.clip(img_vis * STD + MEAN, 0, 1)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(img_vis, cmap="gray"); axes[0].set_title("MRI (FLAIR)");      axes[0].axis("off")
    axes[1].imshow(prob,    cmap="hot");  axes[1].set_title("Probability Map");  axes[1].axis("off")
    axes[2].imshow(mask,    cmap="Reds"); axes[2].set_title(f"Prediction (t={args.threshold})"); axes[2].axis("off")

    out_name = os.path.splitext(os.path.basename(args.image_path))[0]
    save_path = os.path.join(args.output_dir, f"{out_name}_prediction.png")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()

    # Save binary mask
    mask_path = os.path.join(args.output_dir, f"{out_name}_mask.npy")
    np.save(mask_path, mask)

    print(f"Prediction saved → {save_path}")
    print(f"Binary mask saved → {mask_path}")
    print(f"Tumour pixels: {mask.sum()} / {mask.size} ({100*mask.mean():.1f}%)")


if __name__ == "__main__":
    main()
