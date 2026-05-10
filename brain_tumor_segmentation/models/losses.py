"""
models/losses.py
================
Combined segmentation loss = weighted Dice + weighted BCE.

Author: Research Team
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Soft Dice Loss for binary segmentation.

    Dice = 2 * |P ∩ G| / (|P| + |G| + ε)
    Loss = 1 - Dice

    Parameters
    ----------
    smooth : float   Laplace smoothing to prevent division-by-zero.
    """

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        logits  : (B, 1, H, W)  raw model output (before sigmoid)
        targets : (B, 1, H, W)  binary ground-truth masks {0.0, 1.0}

        Returns
        -------
        torch.Tensor  scalar loss
        """
        probs = torch.sigmoid(logits)           # (B, 1, H, W)
        probs   = probs.view(probs.size(0), -1)   # (B, H*W)
        targets = targets.view(targets.size(0), -1)

        intersection = (probs * targets).sum(dim=1)            # (B,)
        union        = probs.sum(dim=1) + targets.sum(dim=1)   # (B,)

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    """
    Weighted combination of Dice Loss and Binary Cross-Entropy.

    loss = α·DiceLoss + β·BCEWithLogitsLoss

    Parameters
    ----------
    dice_weight : float   weight α for Dice component
    bce_weight  : float   weight β for BCE component
    smooth      : float   Dice smoothing factor
    pos_weight  : float   Optional BCE positive-class weight to handle imbalance.
                          If None, no reweighting is applied.
    """

    def __init__(
        self,
        dice_weight: float = 0.5,
        bce_weight:  float = 0.5,
        smooth:      float = 1.0,
        pos_weight:  float = None,
    ) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight  = bce_weight
        self.dice_loss   = DiceLoss(smooth=smooth)

        if pos_weight is not None:
            pw = torch.tensor([pos_weight])
            self.bce_loss = nn.BCEWithLogitsLoss(pos_weight=pw)
        else:
            self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(
        self,
        logits:  torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        logits  : (B, 1, H, W)  raw model output
        targets : (B, 1, H, W)  binary ground-truth

        Returns
        -------
        torch.Tensor  scalar combined loss
        """
        # Move pos_weight to the same device as logits
        if hasattr(self.bce_loss, "pos_weight") and \
           self.bce_loss.pos_weight is not None:
            self.bce_loss.pos_weight = self.bce_loss.pos_weight.to(logits.device)

        dice = self.dice_loss(logits, targets)
        bce  = self.bce_loss(logits, targets)
        return self.dice_weight * dice + self.bce_weight * bce
