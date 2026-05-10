"""
models/fusion.py
================
Multimodal fusion modules that inject CLIP text embeddings into the
UNet feature maps.

Two strategies
--------------
1. ConcatFusion        – spatially tile text features and concatenate
2. CrossAttentionFusion – attend image features over text features

Author: Research Team
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Strategy 1: Concatenation Fusion
# ─────────────────────────────────────────────────────────────────────────────

class ConcatFusion(nn.Module):
    """
    Simple concatenation fusion.

    Given:
        image_features : (B, C_img, H, W)   from UNet bottleneck
        text_features  : (B, C_txt)          from CLIP text encoder

    Steps
    -----
    1. Expand text_features spatially → (B, C_txt, H, W)
    2. Concatenate along channel dim  → (B, C_img + C_txt, H, W)
    3. Project back to C_img via 1×1 conv

    Parameters
    ----------
    image_channels : int   number of image feature channels (C_img)
    text_channels  : int   number of text feature channels  (C_txt = embed_dim)
    """

    def __init__(self, image_channels: int, text_channels: int) -> None:
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2d(
                image_channels + text_channels,
                image_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(image_channels),
            nn.ReLU(inplace=True),
        )
        print(f"[ConcatFusion] img_ch={image_channels}  txt_ch={text_channels} "
              f"-> fused_ch={image_channels}")

    def forward(
        self,
        image_features: torch.Tensor,  # (B, C_img, H, W)
        text_features:  torch.Tensor,  # (B, C_txt)
    ) -> torch.Tensor:
        """
        Returns
        -------
        torch.Tensor  shape (B, C_img, H, W)
        """
        B, C_img, H, W = image_features.shape
        # Expand text embedding spatially
        # (B, C_txt) → (B, C_txt, 1, 1) → (B, C_txt, H, W)
        text_spatial = text_features.unsqueeze(-1).unsqueeze(-1).expand(B, -1, H, W)
        # Concatenate along channel dimension
        fused = torch.cat([image_features, text_spatial], dim=1)  # (B, C_img+C_txt, H, W)
        # Project back to original channel count
        return self.project(fused)  # (B, C_img, H, W)


# ─────────────────────────────────────────────────────────────────────────────
# Strategy 2: Cross-Attention Fusion
# ─────────────────────────────────────────────────────────────────────────────

class CrossAttentionFusion(nn.Module):
    """
    Cross-attention fusion module.

    Image features attend over the text embedding using scaled dot-product
    attention.

    Given:
        image_features : (B, C_img, H, W)
        text_features  : (B, C_txt)

    Steps
    -----
    1. Flatten spatial dims:  (B, H*W, C_img)   [queries]
    2. Expand text:           (B,   1, C_txt)   → project to C_img [key/value]
    3. Multi-head attention: queries attend to key/value
    4. Reshape back:          (B, C_img, H, W)
    5. Residual connection

    Parameters
    ----------
    image_channels : int   C_img
    text_channels  : int   C_txt
    num_heads      : int   attention heads
    dropout        : float attention dropout
    """

    def __init__(
        self,
        image_channels: int,
        text_channels:  int,
        num_heads:      int   = 8,
        dropout:        float = 0.1,
    ) -> None:
        super().__init__()

        # Project text to image channel dimension
        self.text_proj = nn.Linear(text_channels, image_channels)

        # Multi-head cross-attention
        self.attn = nn.MultiheadAttention(
            embed_dim=image_channels,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.norm  = nn.LayerNorm(image_channels)
        self.ffn   = nn.Sequential(
            nn.Linear(image_channels, image_channels * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(image_channels * 4, image_channels),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(image_channels)

        print(f"[CrossAttentionFusion] img_ch={image_channels}  "
              f"txt_ch={text_channels}  heads={num_heads}")

    def forward(
        self,
        image_features: torch.Tensor,  # (B, C_img, H, W)
        text_features:  torch.Tensor,  # (B, C_txt)
    ) -> torch.Tensor:
        """
        Returns
        -------
        torch.Tensor  shape (B, C_img, H, W)
        """
        B, C, H, W = image_features.shape

        # Flatten spatial dimensions: (B, H*W, C)
        img_seq = image_features.view(B, C, H * W).permute(0, 2, 1)  # (B, HW, C)

        # Project text: (B, C_txt) → (B, 1, C_img)
        txt_proj = self.text_proj(text_features).unsqueeze(1)         # (B, 1, C)

        # Cross-attention: queries=img_seq, keys/values=txt_proj
        attn_out, _ = self.attn(query=img_seq, key=txt_proj, value=txt_proj)
        # Residual + LayerNorm
        img_seq = self.norm(img_seq + attn_out)

        # Feed-forward network + residual
        img_seq = self.norm2(img_seq + self.ffn(img_seq))

        # Reshape back to spatial map: (B, HW, C) → (B, C, H, W)
        out = img_seq.permute(0, 2, 1).view(B, C, H, W)
        return out
