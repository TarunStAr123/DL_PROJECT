"""
visualization/tsne_viz.py
=========================
t-SNE embedding visualisation for image and text feature spaces.

Demonstrates multimodal alignment between CLIP text features and
UNet bottleneck image features.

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
from sklearn.manifold import TSNE
from tqdm import tqdm


def extract_embeddings(
    model:         nn.Module,
    dataloader,
    device:        torch.device,
    is_multimodal: bool = True,
    max_samples:   int  = 500,
) -> Dict[str, np.ndarray]:
    """
    Extract image and text embeddings from the model for a dataset.

    Parameters
    ----------
    model        : the trained model (MultimodalUNet or BaselineUNet)
    dataloader   : DataLoader (should return "image" and optionally "text_tokens")
    device       : compute device
    is_multimodal: whether to extract text embeddings
    max_samples  : cap to avoid memory overflow

    Returns
    -------
    dict with:
        "image_embeddings"    : (N, D)  float32 ndarray
        "text_embeddings"     : (N, D)  float32 ndarray  (if multimodal)
        "labels"              : (N,)    int ndarray  (0=no tumour, 1=tumour)
        "patient_ids"         : List[str]
    """
    model.eval()
    img_embeds  = []
    txt_embeds  = []
    labels      = []
    patient_ids = []
    n_collected = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting embeddings", leave=False):
            if n_collected >= max_samples:
                break

            images = batch["image"].to(device)   # (B, 3, H, W)
            masks  = batch["mask"]               # (B, 1, H, W)

            # ── Image embedding: UNet encoder bottleneck ─────────────────
            if hasattr(model, "encode_image_features"):
                feats = model.encode_image_features(images)   # list of tensors
                bottleneck = feats[-1]   # (B, C, h, w)
            elif hasattr(model, "get_encoder_features"):
                feats = model.get_encoder_features(images)
                bottleneck = feats[-1]
            else:
                # Fallback: run encoder manually
                bottleneck = model.unet.encoder(images)[-1]

            # Global average pool → (B, C)
            img_embed = bottleneck.mean(dim=[2, 3])   # (B, C)
            img_embeds.append(img_embed.cpu().float().numpy())

            # ── Text embedding ────────────────────────────────────────────
            if is_multimodal and "text_embed" in batch:
                text_embed = batch["text_embed"].to(device)   # (B, 768)
                if hasattr(model, "encode_text_features"):
                    txt_embed = model.encode_text_features(text_embed)   # (B, D)
                else:
                    txt_embed = model.text_projector(text_embed)
                txt_embeds.append(txt_embed.cpu().float().numpy())

            # ── Labels: 1 if any tumour pixel, else 0 ────────────────────
            label = (masks.view(masks.size(0), -1).sum(1) > 0).long()
            labels.append(label.numpy())

            pids = batch.get("patient_id", ["unknown"] * images.size(0))
            patient_ids.extend(pids)

            n_collected += images.size(0)

    result = {
        "image_embeddings": np.concatenate(img_embeds, axis=0)[:max_samples],
        "labels":           np.concatenate(labels, axis=0)[:max_samples],
        "patient_ids":      patient_ids[:max_samples],
    }
    if txt_embeds:
        result["text_embeddings"] = np.concatenate(txt_embeds, axis=0)[:max_samples]

    print(f"[t-SNE] Collected {len(result['labels'])} samples")
    return result


def plot_tsne(
    embeddings:  np.ndarray,
    labels:      np.ndarray,
    save_path:   str,
    title:       str   = "t-SNE",
    perplexity:  int   = 30,
    n_iter:      int   = 1000,
    random_state: int  = 42,
) -> None:
    """
    Run t-SNE and save a scatter plot coloured by label.

    Parameters
    ----------
    embeddings   : (N, D)  float32 feature matrix
    labels       : (N,)    int array (0 = no tumour, 1 = tumour)
    save_path    : output PNG path
    title        : plot title
    perplexity   : t-SNE perplexity
    n_iter       : t-SNE iterations
    random_state : reproducibility seed
    """
    print(f"[t-SNE] Running on {embeddings.shape} …")
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        max_iter=n_iter,
        random_state=random_state,
        init="pca",
        learning_rate="auto",
    )
    proj = tsne.fit_transform(embeddings)   # (N, 2)

    fig, ax = plt.subplots(figsize=(8, 7))
    colours = {0: "#4C72B0", 1: "#C44E52"}
    labels_str = {0: "No tumour", 1: "Tumour"}

    for label in [0, 1]:
        mask_idx = labels == label
        ax.scatter(
            proj[mask_idx, 0], proj[mask_idx, 1],
            c=colours[label], label=labels_str[label],
            alpha=0.7, s=15, edgecolors="none",
        )

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("t-SNE dim 1"); ax.set_ylabel("t-SNE dim 2")
    ax.legend(fontsize=10, markerscale=2)
    ax.grid(alpha=0.2)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[t-SNE] Saved → {save_path}")


def plot_image_text_tsne(
    image_embeddings: np.ndarray,   # (N, D)
    text_embeddings:  np.ndarray,   # (N, D)
    labels:           np.ndarray,   # (N,)
    save_path:        str,
    perplexity:       int = 30,
    n_iter:           int = 1000,
    random_state:     int = 42,
) -> None:
    """
    Joint t-SNE of both image and text embeddings to visualise modality alignment.

    Markers: circle=image, triangle=text
    Colours: blue=no tumour, red=tumour
    """
    # Project both modalities together
    N = image_embeddings.shape[0]
    # Pad to same dim if needed
    d_img = image_embeddings.shape[1]
    d_txt = text_embeddings.shape[1]

    if d_img != d_txt:
        # Project to common dim via PCA-like truncation
        min_d = min(d_img, d_txt)
        image_embeddings = image_embeddings[:, :min_d]
        text_embeddings  = text_embeddings[:, :min_d]

    combined = np.concatenate([image_embeddings, text_embeddings], axis=0)  # (2N, D)
    all_labels = np.concatenate([labels, labels], axis=0)                   # (2N,)
    modality   = np.array(["image"] * N + ["text"] * N)

    print(f"[t-SNE] Joint image+text projection on {combined.shape} …")
    tsne = TSNE(
        n_components=2, perplexity=perplexity, max_iter=n_iter,
        random_state=random_state, init="pca", learning_rate="auto",
    )
    proj = tsne.fit_transform(combined)   # (2N, 2)

    fig, ax = plt.subplots(figsize=(9, 8))
    colour_map = {0: "#4C72B0", 1: "#C44E52"}
    marker_map = {"image": "o", "text": "^"}
    label_map  = {
        ("image", 0): "Image – No tumour",
        ("image", 1): "Image – Tumour",
        ("text",  0): "Text  – No tumour",
        ("text",  1): "Text  – Tumour",
    }

    for mod in ["image", "text"]:
        for lbl in [0, 1]:
            idx = (modality == mod) & (all_labels == lbl)
            ax.scatter(
                proj[idx, 0], proj[idx, 1],
                c=colour_map[lbl],
                marker=marker_map[mod],
                label=label_map[(mod, lbl)],
                alpha=0.65, s=18, edgecolors="none",
            )

    ax.set_title("Joint Image–Text t-SNE (Multimodal Alignment)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("t-SNE dim 1"); ax.set_ylabel("t-SNE dim 2")
    ax.legend(fontsize=8, markerscale=2, bbox_to_anchor=(1.01, 1), loc="upper left")
    ax.grid(alpha=0.2)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[t-SNE] Saved joint plot → {save_path}")
