"""
visualize.py
============
Standalone visualisation runner.

Generates:
  1. Segmentation panels (input | GT | pred | overlay)
  2. Grad-CAM attention maps
  3. t-SNE embedding plots
  4. Error analysis plots

Usage
-----
python visualize.py \
    --model_path outputs/checkpoints/baseline_unet_best.pth \
    --mode baseline \
    --output_dir outputs/plots

python visualize.py \
    --model_path outputs/checkpoints/multimodal_unet_concat_best.pth \
    --mode multimodal \
    --output_dir outputs/plots

Author: Research Team
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.config import get_baseline_config, get_multimodal_config
from dataset.preprocessing import build_manifest, split_manifest
from dataset.dataloader import build_baseline_loaders, build_multimodal_loaders
from models.baseline_unet import BaselineUNet
from models.multimodal_unet import MultimodalUNet
from utils.seed import set_seed, get_device
from evaluation.error_analysis import (
    compute_per_sample_dice, plot_dice_distribution, visualise_failure_cases,
    print_error_summary,
)
from visualization.tsne_viz import extract_embeddings, plot_tsne, plot_image_text_tsne
from visualization.grad_cam import GradCAM, save_gradcam_visualization


def parse_args():
    parser = argparse.ArgumentParser(description="Visualisation Runner")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--mode",       type=str, default="baseline",
                        choices=["baseline", "multimodal", "multimodal_ca"])
    parser.add_argument("--output_dir", type=str, default="outputs/plots")
    parser.add_argument("--n_samples",  type=int, default=500,
                        help="Max samples for t-SNE")
    parser.add_argument("--slices",     type=int, default=20,
                        help="Slices per volume for manifest")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(42)
    device = get_device("auto")
    os.makedirs(args.output_dir, exist_ok=True)

    is_multimodal = args.mode in ["multimodal", "multimodal_ca"]
    fusion = "cross_attention" if args.mode == "multimodal_ca" else "concat"

    # ── Config & data ─────────────────────────────────────────────────────
    cfg = get_multimodal_config(fusion) if is_multimodal else get_baseline_config()

    # Build manifest and get test split
    all_records = build_manifest(
        images_root=cfg.paths.images_root,
        text_root=cfg.paths.text_root,
        slices_per_volume=args.slices,
    )
    _, _, test_manifest = split_manifest(all_records, seed=42)

    if is_multimodal:
        _, _, test_loader = build_multimodal_loaders(
            [], [], test_manifest,
            batch_size=16, num_workers=0,
        )
    else:
        _, _, test_loader = build_baseline_loaders(
            [], [], test_manifest,
            batch_size=16, num_workers=0,
        )

    # ── Model ─────────────────────────────────────────────────────────────
    if is_multimodal:
        model = MultimodalUNet(
            encoder_name="resnet34",
            encoder_weights=None,
            text_embed_dim=768,
            fusion_type=fusion,
        )
    else:
        model = BaselineUNet(encoder_name="resnet34", encoder_weights=None)

    state = torch.load(args.model_path, map_location=device)
    model.load_state_dict(state["model_state"])
    model = model.to(device).eval()
    print(f"Model loaded from {args.model_path}")

    # -----------------------------------------------------------------
    # 1. Error Analysis
    # -----------------------------------------------------------------
    print("\n[1/3] Running error analysis ...")
    dice_scores, pids, imgs, preds, gts = compute_per_sample_dice(
        model, test_loader, device, is_multimodal=is_multimodal,
    )
    print_error_summary(dice_scores)

    plot_dice_distribution(
        dice_scores,
        save_path=os.path.join(args.output_dir, "dice_distribution.png"),
        title=f"Dice Distribution - {args.mode}",
    )
    visualise_failure_cases(
        dice_scores, pids, imgs, preds, gts,
        save_dir=os.path.join(args.output_dir, "failure_cases"),
        n_worst=8,
    )

    # -----------------------------------------------------------------
    # 2. t-SNE Embeddings
    # -----------------------------------------------------------------
    print("\n[2/3] Computing t-SNE embeddings ...")
    embed_data = extract_embeddings(
        model, test_loader, device,
        is_multimodal=is_multimodal,
        max_samples=args.n_samples,
    )

    plot_tsne(
        embeddings=embed_data["image_embeddings"],
        labels=embed_data["labels"],
        save_path=os.path.join(args.output_dir, "tsne_image_embeddings.png"),
        title="Image Encoder t-SNE",
    )

    if "text_embeddings" in embed_data:
        plot_tsne(
            embeddings=embed_data["text_embeddings"],
            labels=embed_data["labels"],
            save_path=os.path.join(args.output_dir, "tsne_text_embeddings.png"),
            title="CLIP Text Projector t-SNE",
        )
        plot_image_text_tsne(
            image_embeddings=embed_data["image_embeddings"],
            text_embeddings=embed_data["text_embeddings"],
            labels=embed_data["labels"],
            save_path=os.path.join(args.output_dir, "tsne_image_text_joint.png"),
        )

    # -----------------------------------------------------------------
    # 3. Grad-CAM
    # -----------------------------------------------------------------
    print("\n[3/3] Generating Grad-CAM ...")

    # Hook into the last layer of the deepest encoder block
    try:
        if is_multimodal:
            target_layer = list(model.unet.encoder.layer4.children())[-1].conv2
        else:
            target_layer = list(model.model.encoder.layer4.children())[-1].conv2
    except AttributeError:
        # Fallback: use the last conv layer we can find
        target_layer = None
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Conv2d):
                target_layer = mod
        print(f"  Using fallback target layer: {type(target_layer)}")

    if target_layer is not None:
        grad_cam = GradCAM(model=model, target_layer=target_layer, device=device)

        for batch_idx, batch in enumerate(test_loader):
            if batch_idx >= 3:
                break
            image   = batch["image"][[0]].to(device)   # (1, 3, H, W)
            mask_gt = batch["mask"][[0]]

            # Pass text_embed for multimodal model
            text_embed = None
            if is_multimodal and "text_embed" in batch:
                text_embed = batch["text_embed"][[0]].to(device)   # (1, 768)

            cam = grad_cam.generate(image, text_embed=text_embed)
            save_path = os.path.join(
                args.output_dir, f"gradcam_batch{batch_idx:02d}.png"
            )
            save_gradcam_visualization(image, cam, mask_gt, save_path)

        grad_cam.remove_hooks()

    print("\nAll visualisations complete!")


if __name__ == "__main__":
    main()
