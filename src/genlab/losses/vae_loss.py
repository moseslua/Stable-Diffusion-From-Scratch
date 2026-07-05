"""VAE losses."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from genlab.registries import LOSS_REGISTRY
from genlab.utils.batch import get_batch_input


def kl_divergence(mu: Tensor, logvar: Tensor, free_bits: float = 0.0) -> Tensor:
    """Compute KL divergence KL(q(z|x) || p(z)) for diagonal Gaussian.

    KL(N(mu, sigma^2) || N(0, 1)) = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)

    Args:
        mu: Mean [B, D]
        logvar: Log variance [B, D]
        free_bits: Free bits threshold (prevent posterior collapse)

    Returns:
        KL divergence [B] or scalar
    """
    # KL per dimension: -0.5 * (1 + logvar - mu^2 - exp(logvar))
    kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())

    # Sum over dimensions
    kl = torch.sum(kl_per_dim, dim=list(range(1, kl_per_dim.ndim)))

    # Free bits: max(kl, free_bits * D)
    if free_bits > 0:
        num_dims = mu.shape[1:].numel()
        kl = torch.clamp(kl, min=free_bits * num_dims)

    return kl


@LOSS_REGISTRY.register("elbo")
@LOSS_REGISTRY.register("vae_loss")
class ELBOLoss(nn.Module):
    """ELBO loss for VAE: reconstruction + beta * KL."""

    def __init__(
        self,
        beta: float = 1.0,
        reconstruction_type: str = "mse",
        kl_annealing: bool = False,
        kl_anneal_steps: int = 10000,
        free_bits: float = 0.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.beta = beta
        self.reconstruction_type = reconstruction_type
        self.kl_annealing = kl_annealing
        self.kl_anneal_steps = kl_anneal_steps
        self.free_bits = free_bits
        self.reduction = reduction

    def get_beta(self, step: int) -> float:
        """Get annealed beta value."""
        if not self.kl_annealing:
            return self.beta

        # Linear annealing from 0 to beta
        progress = min(step / self.kl_anneal_steps, 1.0)
        return progress * self.beta

    def forward(
        self,
        model_output: dict[str, Tensor],
        batch: dict[str, Tensor],
        step: int,
    ) -> dict[str, Tensor]:
        """Compute ELBO loss.

        Args:
            model_output: Model outputs with 'reconstruction', 'mu', 'logvar'
            batch: Batch with 'image' or data
            step: Training step

        Returns:
            Dictionary with 'loss', 'reconstruction_loss', 'kl_loss'
        """
        x = get_batch_input(batch)
        x_recon = model_output["reconstruction"]
        mu = model_output["mu"]
        logvar = model_output["logvar"]

        # Reconstruction loss
        if self.reconstruction_type == "mse":
            recon_loss = F.mse_loss(x_recon, x, reduction="none")
            recon_loss = recon_loss.view(recon_loss.shape[0], -1).sum(dim=1)
        elif self.reconstruction_type == "bce":
            recon_loss = F.binary_cross_entropy_with_logits(x_recon, x, reduction="none")
            recon_loss = recon_loss.view(recon_loss.shape[0], -1).sum(dim=1)
        else:
            raise ValueError(f"Unknown reconstruction type: {self.reconstruction_type}")

        # KL divergence
        kl = kl_divergence(mu, logvar, self.free_bits)

        # Get current beta
        current_beta = self.get_beta(step)

        # ELBO = E[log p(x|z)] - KL(q(z|x)||p(z))
        # We minimize -ELBO = reconstruction_loss + beta * kl
        if self.reduction == "mean":
            recon_loss = recon_loss.mean()
            kl = kl.mean()
        elif self.reduction == "sum":
            recon_loss = recon_loss.sum()
            kl = kl.sum()

        loss = recon_loss + current_beta * kl

        return {
            "loss": loss,
            "reconstruction_loss": recon_loss,
            "kl_loss": kl,
            "beta": torch.tensor(current_beta),
            "elbo": -loss,  # Negative loss is ELBO
        }
