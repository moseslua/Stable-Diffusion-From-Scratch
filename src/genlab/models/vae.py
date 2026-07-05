"""Variational Autoencoder models."""

from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from genlab.models.autoencoder import ConvDecoder, ConvEncoder, MLPDecoder, MLPEncoder
from genlab.registries import MODEL_REGISTRY
from genlab.utils.batch import get_batch_input


class VAEEncoder(nn.Module):
    """VAE encoder that outputs mu and logvar."""

    def __init__(self, base_encoder: nn.Module, latent_dim: int):
        super().__init__()
        self.base_encoder = base_encoder

        # Get output dimension from base encoder
        net = getattr(base_encoder, "net", None)
        if isinstance(net, nn.Sequential):
            # MLP encoder
            last_layer: nn.Linear | None = None
            for module in reversed(list(net.modules())):
                if isinstance(module, nn.Linear):
                    last_layer = module
                    break
            encoder_out_dim = last_layer.out_features if last_layer else latent_dim
        else:
            # Conv encoder - output is spatial
            encoder_out_dim = None

        self.encoder_out_dim = encoder_out_dim

        if encoder_out_dim:
            # MLP case
            self.fc_mu: nn.Linear | None = nn.Linear(encoder_out_dim, latent_dim)
            self.fc_logvar: nn.Linear | None = nn.Linear(encoder_out_dim, latent_dim)
        else:
            # Conv case - mu and logvar are spatial
            self.fc_mu = None
            self.fc_logvar = None

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Encode to mu and logvar.

        Args:
            x: Input [B, ...]

        Returns:
            mu: Mean [B, latent_dim] or [B, C, H, W]
            logvar: Log variance [B, latent_dim] or [B, C, H, W]
        """
        h = self.base_encoder(x)

        if self.fc_mu is not None:
            if self.fc_logvar is None:
                raise RuntimeError("fc_logvar must be initialized when fc_mu is initialized")
            mu = self.fc_mu(h)
            logvar = self.fc_logvar(h)
        else:
            # For spatial latents, just use the encoder output
            mu = h
            logvar = torch.zeros_like(h)

        return mu, logvar


def reparameterize(mu: Tensor, logvar: Tensor) -> Tensor:
    """Reparameterization trick.

    Args:
        mu: Mean [B, D]
        logvar: Log variance [B, D]

    Returns:
        Sampled latent [B, D]
    """
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std


@MODEL_REGISTRY.register("vae")
class VAE(nn.Module):
    """Variational Autoencoder.

    Note: For conv architecture, this implementation uses spatial latent variables
    (shape [B, latent_dim, H, W]) rather than a single global latent vector.
    This allows the model to preserve spatial information but results in many more
    latent dimensions than a typical VAE.

    To get a global latent vector, you would need to add spatial pooling after encoding.

    Examples:
        >>> # Standard VAE
        >>> model = VAE(architecture="conv", latent_dim=128, beta=1.0)
        >>> batch = {'image': torch.randn(8, 1, 28, 28)}
        >>> output = model(batch)
        >>> print(output['mu'].shape, output['logvar'].shape)

        >>> # Beta-VAE for disentanglement
        >>> model = VAE(architecture="conv", latent_dim=128, beta=4.0)
        >>> samples = model.sample(num_samples=16, device='cuda')

        >>> # MLP for toy data
        >>> model = VAE(architecture="mlp", latent_dim=2)
        >>> batch = {'data': torch.randn(32, 2)}
        >>> output = model(batch)
    """

    def __init__(
        self,
        architecture: str = "conv",
        in_channels: int = 1,
        base_channels: int = 64,
        latent_dim: int = 128,
        num_layers: int = 3,
        image_size: int | None = None,
        mlp_hidden_dims: list[int] | None = None,
        beta: float = 1.0,
        **kwargs,
    ):
        super().__init__()
        self.architecture = architecture
        self.latent_dim = latent_dim
        self.image_size = image_size
        self.num_layers = num_layers
        self.beta = beta
        self.model_type = "vae"
        mlp_hidden_dims = mlp_hidden_dims or [128, 64]
        self.encoder: nn.Module
        self.decoder: nn.Module

        if architecture == "mlp":
            base_encoder = MLPEncoder(
                input_dim=2,
                hidden_dims=mlp_hidden_dims,
                latent_dim=latent_dim,
            )
            self.encoder = VAEEncoder(base_encoder, latent_dim)
            self.decoder = MLPDecoder(
                latent_dim=latent_dim,
                hidden_dims=list(reversed(mlp_hidden_dims)),
                output_dim=2,
            )
        elif architecture == "conv":
            conv_encoder = ConvEncoder(
                in_channels=in_channels,
                base_channels=base_channels,
                latent_channels=latent_dim * 2,
                num_layers=num_layers,
            )
            # For conv, encoder outputs spatial latents
            self.encoder = conv_encoder

            self.decoder = ConvDecoder(
                latent_channels=latent_dim,
                base_channels=base_channels,
                out_channels=in_channels,
                num_layers=num_layers,
            )
        else:
            raise ValueError(f"Unknown architecture: {architecture}")

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Encode input to mu and logvar."""
        if self.architecture == "mlp":
            return cast(tuple[Tensor, Tensor], self.encoder(x))
        else:
            # For conv, we use the encoder directly and split channels
            h = cast(Tensor, self.encoder(x))
            # Split into mu and logvar
            mu, logvar = torch.chunk(h, 2, dim=1)
            return mu, logvar

    def decode(self, z: Tensor) -> Tensor:
        """Decode latent to reconstruction."""
        return cast(Tensor, self.decoder(z))

    def _match_image_size(self, x: Tensor, target_size: tuple[int, int] | None = None) -> Tensor:
        if x.ndim != 4:
            return x
        if target_size is None and self.image_size is not None:
            target_size = (self.image_size, self.image_size)
        if target_size is not None and x.shape[-2:] != target_size:
            return F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
        return x

    def forward(self, batch: dict[str, Tensor], **kwargs) -> dict[str, Tensor]:
        """Forward pass.

        Args:
            batch: Dictionary with 'image' or data

        Returns:
            Dictionary with 'reconstruction', 'mu', 'logvar', 'z'
        """
        x = get_batch_input(batch)

        mu, logvar = self.encode(x)
        z = reparameterize(mu, logvar)
        x_recon = self.decode(z)
        target_size = (int(x.shape[-2]), int(x.shape[-1])) if x.ndim == 4 else None
        x_recon = self._match_image_size(x_recon, target_size)

        return {
            "reconstruction": x_recon,
            "mu": mu,
            "logvar": logvar,
            "z": z,
        }

    def sample(self, num_samples: int, device: str = "cpu", **kwargs) -> Tensor:
        """Generate samples from prior p(z) = N(0, I)."""
        if self.architecture == "mlp":
            z = torch.randn(num_samples, self.latent_dim, device=device)
        else:
            latent_size = 4
            if self.image_size is not None:
                latent_size = max(1, self.image_size // (2**self.num_layers))
            z = torch.randn(num_samples, self.latent_dim, latent_size, latent_size, device=device)

        with torch.no_grad():
            samples = self.decode(z)

        return self._match_image_size(samples)


@MODEL_REGISTRY.register("beta_vae")
class BetaVAE(VAE):
    """Beta-VAE with weighted KL term."""

    def __init__(self, beta: float = 4.0, **kwargs):
        super().__init__(beta=beta, **kwargs)
        self.model_type = "beta_vae"


@MODEL_REGISTRY.register("conditional_vae")
@MODEL_REGISTRY.register("cvae")
class ConditionalVAE(VAE):
    """Conditional VAE with class conditioning."""

    def __init__(
        self,
        num_classes: int = 10,
        class_embed_dim: int = 128,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.class_embed_dim = class_embed_dim
        self.model_type = "conditional_vae"

        self.class_embedding = nn.Embedding(num_classes, class_embed_dim)
        architecture = kwargs.get("architecture", "conv")
        latent_dim = kwargs.get("latent_dim", 128)

        if architecture == "mlp":
            mlp_hidden_dims = kwargs.get("mlp_hidden_dims") or [128, 64]
            self.encoder = VAEEncoder(
                MLPEncoder(
                    input_dim=2 + class_embed_dim,
                    hidden_dims=mlp_hidden_dims,
                    latent_dim=latent_dim,
                ),
                latent_dim,
            )
            self.decoder = MLPDecoder(
                latent_dim=latent_dim + class_embed_dim,
                hidden_dims=list(reversed(mlp_hidden_dims)),
                output_dim=2,
            )
        elif architecture == "conv":
            in_channels = kwargs.get("in_channels", 1)
            base_channels = kwargs.get("base_channels", 64)
            num_layers = kwargs.get("num_layers", 3)
            self.encoder = ConvEncoder(
                in_channels=in_channels + class_embed_dim,
                base_channels=base_channels,
                latent_channels=latent_dim * 2,
                num_layers=num_layers,
            )
            self.decoder = ConvDecoder(
                latent_channels=latent_dim + class_embed_dim,
                base_channels=base_channels,
                out_channels=in_channels,
                num_layers=num_layers,
            )

    def forward(self, batch: dict[str, Tensor], **kwargs) -> dict[str, Tensor]:
        """Forward pass with conditioning."""
        x = get_batch_input(batch)
        labels = batch.get("label")
        if labels is None:
            raise ValueError("ConditionalVAE requires a 'label' tensor in the batch")
        labels = labels.to(device=x.device, dtype=torch.long)
        original_x = x

        class_emb = self.class_embedding(labels)
        if self.architecture == "conv":
            B, _, H, W = x.shape
            class_emb = class_emb.view(B, -1, 1, 1).expand(B, -1, H, W)
            x = torch.cat([x, class_emb], dim=1)
        else:
            x = torch.cat([x, class_emb], dim=1)

        mu, logvar = self.encode(x)
        z = reparameterize(mu, logvar)

        if self.architecture == "conv":
            _, _, H, W = z.shape
            class_emb_dec = self.class_embedding(labels).view(B, -1, 1, 1).expand(B, -1, H, W)
            z = torch.cat([z, class_emb_dec], dim=1)
        else:
            z = torch.cat([z, self.class_embedding(labels)], dim=1)

        x_recon = self.decode(z)
        target_size = (
            (int(original_x.shape[-2]), int(original_x.shape[-1])) if original_x.ndim == 4 else None
        )
        x_recon = self._match_image_size(x_recon, target_size)

        return {
            "reconstruction": x_recon,
            "mu": mu,
            "logvar": logvar,
            "z": z,
        }

    def sample(
        self, num_samples: int, device: str = "cpu", labels: Tensor | None = None, **kwargs
    ) -> Tensor:
        """Generate conditional samples."""
        if labels is None:
            # Sample random labels
            labels = torch.randint(0, self.num_classes, (num_samples,), device=device)
        else:
            labels = labels.to(device=device, dtype=torch.long)

        if self.architecture == "mlp":
            z = torch.randn(num_samples, self.latent_dim, device=device)
            z = torch.cat([z, self.class_embedding(labels)], dim=1)
        else:
            latent_size = 4
            if self.image_size is not None:
                latent_size = max(1, self.image_size // (2**self.num_layers))
            z = torch.randn(num_samples, self.latent_dim, latent_size, latent_size, device=device)

            class_emb = self.class_embedding(labels).view(num_samples, -1, 1, 1)
            class_emb = class_emb.expand(num_samples, -1, z.shape[2], z.shape[3])
            z = torch.cat([z, class_emb], dim=1)

        with torch.no_grad():
            samples = self.decode(z)

        return self._match_image_size(samples)
