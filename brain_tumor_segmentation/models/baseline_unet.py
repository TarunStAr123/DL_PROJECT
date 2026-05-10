"""
models/baseline_unet.py
=======================
Image-only baseline segmentation model built on segmentation_models_pytorch.

Architecture
------------
UNet with ResNet-34 encoder pre-trained on ImageNet.
Input  : (B, 3, 256, 256)
Output : (B, 1, 256, 256)  logits (no sigmoid — applied in loss/eval)

Author: Research Team
"""

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn


class BaselineUNet(nn.Module):
    """
    Standard UNet for binary tumour segmentation (image-only baseline).

    Parameters
    ----------
    encoder_name    : str   ResNet variant, e.g. "resnet34"
    encoder_weights : str   Pre-trained weights, e.g. "imagenet"
    in_channels     : int   Number of input image channels (3 for RGB/FLAIR)
    num_classes     : int   Number of output segmentation classes (1 for binary)
    decoder_dropout : float Dropout in the UNet decoder
    """

    def __init__(
        self,
        encoder_name:    str   = "resnet34",
        encoder_weights: str   = "imagenet",
        in_channels:     int   = 3,
        num_classes:     int   = 1,
        decoder_dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_classes,
            activation=None,            # raw logits
            decoder_use_batchnorm=True,
            decoder_channels=(256, 128, 64, 32, 16),
            decoder_dropout=decoder_dropout,
        )

        # Store key dimensions for sanity checks
        self.in_channels  = in_channels
        self.num_classes  = num_classes
        self.encoder_name = encoder_name

        # Count parameters
        n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[BaselineUNet] encoder={encoder_name} | "
              f"params={n_params / 1e6:.2f}M")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor  shape (B, 3, H, W)  float32

        Returns
        -------
        torch.Tensor  shape (B, 1, H, W)  float32  (logits)
        """
        return self.model(x)   # (B, 1, H, W)

    def get_encoder_features(self, x: torch.Tensor):
        """
        Extract intermediate encoder feature maps.
        Useful for Grad-CAM and embedding visualisation.

        Returns
        -------
        List[torch.Tensor]  multi-scale feature maps from the encoder
        """
        return self.model.encoder(x)
