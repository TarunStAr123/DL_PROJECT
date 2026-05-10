"""
visualization/grad_cam.py
=========================
Gradient-weighted Class Activation Mapping (Grad-CAM) for the UNet encoder.

Shows which spatial regions the model focuses on when making predictions.
Particularly useful for verifying that the model attends to tumour regions.

Reference: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks
via Gradient-based Localization", ICCV 2017.

Author: Research Team
"""

import os
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """
    Grad-CAM implementation for a UNet-based model.

    Hooks into a specified convolutional layer of the encoder and computes
    class activation maps.

    Parameters
    ----------
    model      : nn.Module   The segmentation model (baseline or multimodal)
    target_layer : nn.Module  The convolutional layer to hook
                              (typically the last conv of the deepest encoder block)
    device     : torch.device
    """

    def __init__(
        self,
        model:        nn.Module,
        target_layer: nn.Module,
        device:       torch.device,
    ) -> None:
        self.model        = model
        self.target_layer = target_layer
        self.device       = device

        self._gradients: Optional[torch.Tensor] = None
        self._activations: Optional[torch.Tensor] = None

        # Register forward + backward hooks
        self._fwd_hook = target_layer.register_forward_hook(self._save_activation)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        """Store forward activations."""
        self._activations = output.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        """Store backward gradients."""
        self._gradients = grad_out[0].detach()

    def generate(
        self,
        image:        torch.Tensor,          # (1, 3, H, W)
        text_embed:   Optional[torch.Tensor] = None,  # (1, 768) pre-computed CLIP
        target_size:  tuple = (256, 256),
    ) -> np.ndarray:
        """
        Compute Grad-CAM heatmap for a single image.

        Parameters
        ----------
        image      : (1, 3, H, W)  normalised input tensor
        text_embed : (1, 768) optional pre-computed CLIP embedding (multimodal)
        target_size: (H, W)  output heatmap resolution

        Returns
        -------
        np.ndarray  shape (H, W)  values in [0, 1]
        """
        self.model.eval()
        image = image.to(self.device).requires_grad_(False)

        # Forward pass – enable grad for Grad-CAM
        with torch.enable_grad():
            image = image.requires_grad_(True)

            if text_embed is not None:
                text_embed = text_embed.to(self.device)
                logits = self.model(image, text_embed)
            else:
                logits = self.model(image)

            # Use mean logit as the scalar score to backpropagate from
            score = logits.mean()
            self.model.zero_grad()
            score.backward()

        # ── Grad-CAM computation ──────────────────────────────────────────
        # gradients  : (1, C, h, w)
        # activations: (1, C, h, w)
        grads   = self._gradients    # (1, C, h, w)
        acts    = self._activations  # (1, C, h, w)

        # Global average pool gradients: (1, C)
        weights = grads.mean(dim=[2, 3], keepdim=True)  # (1, C, 1, 1)

        # Weighted sum of activation maps
        cam = (weights * acts).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)                                  # ReLU to keep only positive influence

        # Resize to input resolution
        cam = F.interpolate(
            cam, size=target_size, mode="bilinear", align_corners=False
        )

        # Normalise to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
        else:
            cam = np.zeros_like(cam)

        return cam.astype(np.float32)

    def remove_hooks(self) -> None:
        """Remove registered hooks (call this when done)."""
        self._fwd_hook.remove()
        self._bwd_hook.remove()


def save_gradcam_visualization(
    image:    torch.Tensor,   # (1, 3, H, W)
    cam:      np.ndarray,     # (H, W) in [0,1]
    mask_gt:  Optional[torch.Tensor],  # (1, 1, H, W)
    save_path: str,
    alpha:     float = 0.5,
) -> None:
    """
    Save a 3-panel Grad-CAM visualisation:
      Input MRI | Grad-CAM heatmap | Overlay

    Parameters
    ----------
    image     : input MRI tensor
    cam       : Grad-CAM heatmap
    mask_gt   : optional ground-truth mask
    save_path : output file
    alpha     : heatmap overlay opacity
    """
    MEAN = np.array([0.485, 0.456, 0.406])
    STD  = np.array([0.229, 0.224, 0.225])

    img_np = image.detach().squeeze().cpu().numpy().transpose(1, 2, 0)
    img_np = np.clip(img_np * STD + MEAN, 0, 1)

    # Convert Grad-CAM to RGBA heatmap
    heatmap = cm.jet(cam)[:, :, :3]   # (H, W, 3)  RGB

    # Blend
    overlay = alpha * heatmap + (1 - alpha) * img_np
    overlay = np.clip(overlay, 0, 1)

    ncols = 4 if mask_gt is not None else 3
    fig, axes = plt.subplots(1, ncols, figsize=(ncols * 4, 4))
    fig.suptitle("Grad-CAM Explainability", fontsize=12, fontweight="bold")

    axes[0].imshow(img_np, cmap="gray"); axes[0].set_title("MRI Input"); axes[0].axis("off")
    axes[1].imshow(cam, cmap="jet");     axes[1].set_title("Grad-CAM");  axes[1].axis("off")
    axes[2].imshow(overlay);             axes[2].set_title("Overlay");   axes[2].axis("off")

    if mask_gt is not None:
        gt_np = mask_gt.squeeze().cpu().numpy()
        axes[3].imshow(gt_np, cmap="Reds"); axes[3].set_title("GT Mask"); axes[3].axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[GradCAM] Saved → {save_path}")
