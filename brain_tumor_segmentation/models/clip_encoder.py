"""
models/clip_encoder.py
======================
Text embedding projector for the multimodal UNet.

Since the BraTS text data contains PRE-COMPUTED CLIP embeddings
(shape: (1, 128, 768), already extracted with a CLIP ViT-L/14 or similar),
this module provides a lightweight MLP projector that maps the 768-dim
embedding to any required bottleneck dimension.

No CLIP model download is needed at runtime — embeddings are loaded
directly from the pre-computed .npy files.

Author: Research Team
"""

import torch
import torch.nn as nn
from typing import Optional


class TextEmbeddingProjector(nn.Module):
    """
    MLP projector that maps pre-computed CLIP text embeddings to the
    required bottleneck dimension for fusion with UNet features.

    Input : (B, 768)   mean-pooled CLIP text embedding
    Output: (B, out_dim)  projected text features

    Architecture:
        Linear(768 -> hidden_dim) -> GELU -> Dropout -> Linear(hidden_dim -> out_dim)

    Parameters
    ----------
    in_dim    : int   Dimension of input text embedding (default 768)
    out_dim   : int   Target projection dimension (should match UNet bottleneck channels)
    hidden_dim: int   Hidden dimension of the projector MLP (default 512)
    dropout   : float Dropout probability (default 0.1)
    """

    def __init__(
        self,
        in_dim:     int   = 768,
        out_dim:    int   = 512,
        hidden_dim: int   = 512,
        dropout:    float = 0.1,
    ) -> None:
        super().__init__()
        self.in_dim  = in_dim
        self.out_dim = out_dim

        self.projector = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

        # Layer norm for stability
        self.norm = nn.LayerNorm(out_dim)

        n_params = sum(p.numel() for p in self.parameters())
        print(f"[TextEmbeddingProjector] {in_dim} -> {out_dim} | "
              f"params={n_params/1e3:.1f}K")

    def forward(self, text_embed: torch.Tensor) -> torch.Tensor:
        """
        Project text embedding to bottleneck dimension.

        Parameters
        ----------
        text_embed : torch.Tensor  shape (B, 768)  float32

        Returns
        -------
        torch.Tensor  shape (B, out_dim)  float32
        """
        return self.norm(self.projector(text_embed))


# Keep backward-compatible alias
CLIPTextEncoder = TextEmbeddingProjector
