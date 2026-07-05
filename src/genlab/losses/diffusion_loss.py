"""Diffusion losses."""

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from genlab.registries import LOSS_REGISTRY


@LOSS_REGISTRY.register("diffusion")
@LOSS_REGISTRY.register("diffusion_loss")
class DiffusionLoss(nn.Module):
    """Simple diffusion loss (Ho et al. 2020)."""

    def __init__(
        self,
        loss_type: str = "mse",  # mse, l1, huber
        reduction: str = "mean",
    ):
        super().__init__()
        self.loss_type = loss_type
        self.reduction = reduction

    def forward(
        self,
        model_output: dict[str, Tensor],
        batch: dict[str, Tensor],
        step: int,
    ) -> dict[str, Tensor]:
        """Compute diffusion loss.

        Args:
            model_output: Model outputs with 'model_output' and 'target'
            batch: Original batch
            step: Training step

        Returns:
            Dictionary with 'loss'
        """
        pred = model_output["model_output"]
        target = model_output["target"]

        if self.loss_type == "mse":
            loss = F.mse_loss(pred, target, reduction=self.reduction)
        elif self.loss_type == "l1":
            loss = F.l1_loss(pred, target, reduction=self.reduction)
        elif self.loss_type == "huber":
            loss = F.smooth_l1_loss(pred, target, reduction=self.reduction)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        return {
            "loss": loss,
            "diffusion_loss": loss,
        }


@LOSS_REGISTRY.register("diffusion_vlb")
class DiffusionVLBLoss(nn.Module):
    """Variational lower bound loss for diffusion (optional, more complex)."""

    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction

    def forward(
        self,
        model_output: dict[str, Tensor],
        batch: dict[str, Tensor],
        step: int,
    ) -> dict[str, Tensor]:
        """Compute VLB loss."""
        # Simplified - full VLB is more complex
        # For now, use simple MSE
        pred = model_output["model_output"]
        target = model_output["target"]

        loss = F.mse_loss(pred, target, reduction=self.reduction)

        return {
            "loss": loss,
            "vlb_loss": loss,
        }
