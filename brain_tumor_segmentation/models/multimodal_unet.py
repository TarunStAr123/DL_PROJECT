"""
models/multimodal_unet.py
=========================
Text-guided multimodal UNet that fuses pre-computed CLIP text embeddings
into the UNet bottleneck via either concatenation or cross-attention.

Architecture Overview
---------------------
Input MRI (B, 3, H, W)
        |
   UNet Encoder (ResNet-34)
        |  <- multi-scale feature maps
        v
   UNet Bottleneck features (B, 512, H/32, W/32)
        |
   [Fusion Module] <- projected text embedding (B, 512)
        |              (projected from 768-dim pre-computed CLIP via MLP)
        |
   UNet Decoder (skip connections + transposed convs)
        |
   Output (B, 1, H, W)  logits

Author: Research Team
"""

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

from models.clip_encoder import TextEmbeddingProjector
from models.fusion import ConcatFusion, CrossAttentionFusion


class MultimodalUNet(nn.Module):
    """
    Text-guided UNet for brain tumour segmentation.

    The pre-computed CLIP text embedding (768-dim) is projected to the
    UNet bottleneck dimension via a lightweight MLP, then fused into the
    deepest encoder feature map before passing to the decoder.

    Parameters
    ----------
    encoder_name     : str    ResNet backbone, e.g. "resnet34"
    encoder_weights  : str    Pre-trained weights source, e.g. "imagenet"
    in_channels      : int    Input image channels (3)
    num_classes      : int    Output segmentation channels (1 = binary)
    text_embed_dim   : int    Input CLIP embedding dimension (768)
    fusion_type      : str    "concat" | "cross_attention"
    attn_heads       : int    Number of attention heads (for cross_attention)
    decoder_dropout  : float  Dropout in UNet decoder
    projector_hidden : int    Hidden dim of the text projector MLP
    """

    # Bottleneck channel count for each ResNet encoder variant
    _BOTTLENECK_CHANNELS = {
        "resnet18":  512,
        "resnet34":  512,
        "resnet50":  2048,
        "resnet101": 2048,
    }

    def __init__(
        self,
        encoder_name:     str   = "resnet34",
        encoder_weights:  str   = "imagenet",
        in_channels:      int   = 3,
        num_classes:      int   = 1,
        text_embed_dim:   int   = 768,    # dim of pre-computed CLIP embeddings
        fusion_type:      str   = "concat",
        attn_heads:       int   = 8,
        decoder_dropout:  float = 0.1,
        projector_hidden: int   = 512,
    ) -> None:
        super().__init__()

        self.fusion_type  = fusion_type
        self.encoder_name = encoder_name

        # ── UNet backbone ────────────────────────────────────────────────
        self.unet = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_classes,
            activation=None,
            decoder_use_batchnorm=True,
            decoder_channels=(256, 128, 64, 32, 16),
            decoder_dropout=decoder_dropout,
        )

        bottleneck_ch = self._BOTTLENECK_CHANNELS.get(encoder_name, 512)

        # ── Text projector: 768 -> bottleneck_ch ─────────────────────────
        self.text_projector = TextEmbeddingProjector(
            in_dim=text_embed_dim,
            out_dim=bottleneck_ch,
            hidden_dim=projector_hidden,
        )

        # ── Fusion module ─────────────────────────────────────────────────
        if fusion_type == "concat":
            self.fusion = ConcatFusion(
                image_channels=bottleneck_ch,
                text_channels=bottleneck_ch,   # after projection
            )
        elif fusion_type == "cross_attention":
            self.fusion = CrossAttentionFusion(
                image_channels=bottleneck_ch,
                text_channels=bottleneck_ch,
                num_heads=attn_heads,
            )
        else:
            raise ValueError(
                f"Unknown fusion_type '{fusion_type}'. "
                f"Choose 'concat' or 'cross_attention'."
            )

        n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[MultimodalUNet] encoder={encoder_name} | fusion={fusion_type} | "
              f"trainable_params={n_params/1e6:.2f}M")

    def forward(
        self,
        image:      torch.Tensor,   # (B, 3, H, W)
        text_embed: torch.Tensor,   # (B, 768)  pre-computed CLIP embedding
    ) -> torch.Tensor:
        """
        Multimodal forward pass.

        Parameters
        ----------
        image      : (B, 3, H, W)  normalised FLAIR MRI slice
        text_embed : (B, 768)      pre-computed CLIP text embedding

        Returns
        -------
        torch.Tensor  shape (B, 1, H, W)  segmentation logits
        """
        # ── Step 1: Encode image through UNet encoder ──────────────────
        features = list(self.unet.encoder(image))   # list of feature maps

        # Bottleneck = deepest encoder feature (index -1)
        # Shape: (B, 512, H/32, W/32)  for ResNet-34
        bottleneck = features[-1]

        # ── Step 2: Project text embedding to bottleneck dimension ─────
        # (B, 768) -> (B, 512)
        text_proj = self.text_projector(text_embed)   # (B, bottleneck_ch)

        # ── Step 3: Fuse text into bottleneck ─────────────────────────
        fused_bottleneck = self.fusion(bottleneck, text_proj)

        # Replace bottleneck with fused version
        features[-1] = fused_bottleneck

        # ── Step 4: Decode ─────────────────────────────────────────────
        try:
            decoder_output = self.unet.decoder(features)   # smp >= 0.3
        except TypeError:
            decoder_output = self.unet.decoder(*features)  # smp < 0.3

        # ── Step 5: Segmentation head ──────────────────────────────────
        logits = self.unet.segmentation_head(decoder_output)   # (B, 1, H, W)

        return logits

    def encode_image_features(self, image: torch.Tensor):
        """Extract multi-scale encoder features (for Grad-CAM, t-SNE)."""
        return list(self.unet.encoder(image))

    def encode_text_features(self, text_embed: torch.Tensor) -> torch.Tensor:
        """Project text embedding (for t-SNE analysis)."""
        return self.text_projector(text_embed)
