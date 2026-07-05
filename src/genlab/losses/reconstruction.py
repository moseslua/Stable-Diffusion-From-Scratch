"""Reconstruction losses."""

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from genlab.registries import LOSS_REGISTRY
from genlab.utils.batch import get_batch_input


@LOSS_REGISTRY.register("reconstruction")
@LOSS_REGISTRY.register("mse")
class ReconstructionLoss(nn.Module):
    """Reconstruction loss for autoencoders."""

    def __init__(
        self,
        loss_type: str = "mse",  # mse, bce, l1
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
        """Compute reconstruction loss.

        Args:
            model_output: Model outputs with 'reconstruction'
            batch: Batch with 'image' or data
            step: Training step

        Returns:
            Dictionary with 'loss' and components
        """
        x = get_batch_input(batch)
        x_recon = model_output["reconstruction"]

        if self.loss_type == "mse":
            recon_loss = F.mse_loss(x_recon, x, reduction=self.reduction)
        elif self.loss_type == "bce":
            # Assumes inputs are in [0, 1]
            recon_loss = F.binary_cross_entropy_with_logits(x_recon, x, reduction=self.reduction)
        elif self.loss_type == "l1":
            recon_loss = F.l1_loss(x_recon, x, reduction=self.reduction)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        # Add sparsity loss if present (for sparse autoencoder)
        total_loss = recon_loss
        if "sparsity_loss" in model_output:
            sparsity_loss = model_output["sparsity_loss"]
            total_loss = total_loss + sparsity_loss
            return {
                "loss": total_loss,
                "reconstruction_loss": recon_loss,
                "sparsity_loss": sparsity_loss,
            }

        return {
            "loss": total_loss,
            "reconstruction_loss": recon_loss,
        }
