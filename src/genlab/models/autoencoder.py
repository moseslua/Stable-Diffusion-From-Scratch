"""Autoencoder models."""

from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from genlab.registries import MODEL_REGISTRY
from genlab.utils.batch import get_batch_input


class MLPEncoder(nn.Module):
    """MLP encoder for toy 2D data."""

    def __init__(
        self,
        input_dim: int = 2,
        hidden_dims: list[int] | None = None,
        latent_dim: int = 2,
    ):
        super().__init__()
        hidden_dims = hidden_dims or [128, 64]
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev_dim, hidden_dim),
                    nn.ReLU(),
                ]
            )
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, latent_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        """Encode input.

        Args:
            x: Input [B, D]

        Returns:
            Latent code [B, latent_dim]
        """
        return cast(Tensor, self.net(x))


class MLPDecoder(nn.Module):
    """MLP decoder for toy 2D data."""

    def __init__(
        self,
        latent_dim: int = 2,
        hidden_dims: list[int] | None = None,
        output_dim: int = 2,
    ):
        super().__init__()
        hidden_dims = hidden_dims or [64, 128]
        layers = []
        prev_dim = latent_dim
        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev_dim, hidden_dim),
                    nn.ReLU(),
                ]
            )
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z: Tensor) -> Tensor:
        """Decode latent code.

        Args:
            z: Latent code [B, latent_dim]

        Returns:
            Reconstruction [B, D]
        """
        return cast(Tensor, self.net(z))


class ConvEncoder(nn.Module):
    """Convolutional encoder for images."""

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 64,
        latent_channels: int = 128,
        num_layers: int = 3,
    ):
        super().__init__()
        layers = []
        curr_channels = in_channels

        for i in range(num_layers):
            out_channels = base_channels * (2**i)
            layers.extend(
                [
                    nn.Conv2d(curr_channels, out_channels, 4, 2, 1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(),
                ]
            )
            curr_channels = out_channels

        # Final conv to latent space
        layers.append(nn.Conv2d(curr_channels, latent_channels, 3, 1, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        """Encode image.

        Args:
            x: Image [B, C, H, W]

        Returns:
            Latent [B, latent_channels, H', W']
        """
        return cast(Tensor, self.net(x))


class ConvDecoder(nn.Module):
    """Convolutional decoder for images."""

    def __init__(
        self,
        latent_channels: int = 128,
        base_channels: int = 64,
        out_channels: int = 1,
        num_layers: int = 3,
    ):
        super().__init__()
        layers = []

        # Start from latent
        curr_channels = latent_channels

        for i in range(num_layers - 1, -1, -1):
            out_ch = base_channels * (2**i) if i > 0 else out_channels
            layers.extend(
                [
                    nn.ConvTranspose2d(curr_channels, out_ch, 4, 2, 1),
                    nn.BatchNorm2d(out_ch) if i > 0 else nn.Identity(),
                    nn.ReLU() if i > 0 else nn.Tanh(),
                ]
            )
            curr_channels = out_ch

        self.net = nn.Sequential(*layers)

    def forward(self, z: Tensor) -> Tensor:
        """Decode latent code.

        Args:
            z: Latent [B, latent_channels, H, W]

        Returns:
            Image [B, out_channels, H', W']
        """
        return cast(Tensor, self.net(z))


@MODEL_REGISTRY.register("autoencoder")
@MODEL_REGISTRY.register("ae")
class Autoencoder(nn.Module):
    """Vanilla Autoencoder.

    Examples:
        >>> # For images
        >>> model = Autoencoder(architecture="conv", in_channels=1, latent_channels=128)
        >>> batch = {'image': torch.randn(8, 1, 28, 28)}
        >>> output = model(batch)
        >>> print(output['reconstruction'].shape)
        torch.Size([8, 1, 28, 28])

        >>> # For toy 2D data
        >>> model = Autoencoder(architecture="mlp", latent_dim=2)
        >>> batch = {'data': torch.randn(32, 2)}
        >>> output = model(batch)
    """

    def __init__(
        self,
        architecture: str = "conv",
        in_channels: int = 1,
        base_channels: int = 64,
        latent_channels: int = 128,
        latent_dim: int = 2,
        num_layers: int = 3,
        image_size: int | None = None,
        mlp_hidden_dims: list[int] | None = None,
        **kwargs,
    ):
        super().__init__()
        self.architecture = architecture
        self.image_size = image_size
        self.latent_dim = latent_dim
        self.latent_channels = latent_channels
        self.num_layers = num_layers
        self.model_type = "autoencoder"
        mlp_hidden_dims = mlp_hidden_dims or [128, 64]
        self.encoder: nn.Module
        self.decoder: nn.Module

        if architecture == "mlp":
            self.encoder = MLPEncoder(
                input_dim=2,
                hidden_dims=mlp_hidden_dims,
                latent_dim=latent_dim,
            )
            self.decoder = MLPDecoder(
                latent_dim=latent_dim,
                hidden_dims=list(reversed(mlp_hidden_dims)),
                output_dim=2,
            )
        elif architecture == "conv":
            self.encoder = ConvEncoder(
                in_channels=in_channels,
                base_channels=base_channels,
                latent_channels=latent_channels,
                num_layers=num_layers,
            )
            self.decoder = ConvDecoder(
                latent_channels=latent_channels,
                base_channels=base_channels,
                out_channels=in_channels,
                num_layers=num_layers,
            )
        else:
            raise ValueError(f"Unknown architecture: {architecture}")

    def encode(self, x: Tensor) -> Tensor:
        """Encode input to latent space."""
        return cast(Tensor, self.encoder(x))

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
            Dictionary with 'reconstruction' and 'latent'
        """
        # Handle both image and toy2d data
        x = get_batch_input(batch)

        z = self.encode(x)
        x_recon = self.decode(z)
        target_size = (int(x.shape[-2]), int(x.shape[-1])) if x.ndim == 4 else None
        x_recon = self._match_image_size(x_recon, target_size)

        return {
            "reconstruction": x_recon,
            "latent": z,
        }

    def sample(self, num_samples: int, device: str = "cpu", **kwargs) -> Tensor:
        """Generate samples (not well-defined for vanilla AE)."""
        # Sample from latent space (crude, no learned prior)
        if self.architecture == "mlp":
            z = torch.randn(num_samples, self.latent_dim, device=device)
        else:
            latent_size = 4
            if self.image_size is not None:
                latent_size = max(1, self.image_size // (2**self.num_layers))
            z = torch.randn(
                num_samples,
                self.latent_channels,
                latent_size,
                latent_size,
                device=device,
            )
        return self._match_image_size(self.decode(z))


@MODEL_REGISTRY.register("denoising_autoencoder")
@MODEL_REGISTRY.register("dae")
class DenoisingAutoencoder(Autoencoder):
    """Denoising Autoencoder - adds noise during training."""

    def __init__(
        self,
        noise_type: str = "gaussian",
        noise_factor: float = 0.3,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.noise_type = noise_type
        self.noise_factor = noise_factor
        self.model_type = "denoising_autoencoder"

    def add_noise(self, x: Tensor, training: bool = True) -> Tensor:
        """Add corruption noise to input."""
        if not training:
            return x

        if self.noise_type == "gaussian":
            noise = torch.randn_like(x) * self.noise_factor
            return x + noise
        elif self.noise_type == "masking":
            mask = torch.rand_like(x) > self.noise_factor
            return x * mask.float()
        elif self.noise_type == "salt_pepper":
            noise = torch.rand_like(x)
            x_noisy = x.clone()
            x_noisy[noise < self.noise_factor / 2] = -1  # Salt
            x_noisy[noise > 1 - self.noise_factor / 2] = 1  # Pepper
            return x_noisy
        else:
            raise ValueError(f"Unknown noise type: {self.noise_type}")

    def forward(self, batch: dict[str, Tensor], **kwargs) -> dict[str, Tensor]:
        """Forward pass with noise corruption."""
        x = get_batch_input(batch)

        # Add noise to input
        x_noisy = self.add_noise(x, training=self.training)

        # Encode noisy input
        z = self.encode(x_noisy)

        # Decode to clean reconstruction
        x_recon = self.decode(z)
        target_size = (int(x.shape[-2]), int(x.shape[-1])) if x.ndim == 4 else None
        x_recon = self._match_image_size(x_recon, target_size)

        return {
            "reconstruction": x_recon,
            "latent": z,
            "noisy_input": x_noisy,
        }


@MODEL_REGISTRY.register("sparse_autoencoder")
class SparseAutoencoder(Autoencoder):
    """Sparse Autoencoder with L1 or KL sparsity penalty."""

    def __init__(
        self,
        sparsity_type: str = "l1",  # l1 or kl
        sparsity_weight: float = 1e-3,
        target_sparsity: float = 0.05,  # For KL sparsity
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.sparsity_type = sparsity_type
        self.sparsity_weight = sparsity_weight
        self.target_sparsity = target_sparsity
        self.model_type = "sparse_autoencoder"

    def forward(self, batch: dict[str, Tensor], **kwargs) -> dict[str, Tensor]:
        """Forward pass with sparsity tracking."""
        x = get_batch_input(batch)

        z = self.encode(x)
        x_recon = self.decode(z)
        target_size = (int(x.shape[-2]), int(x.shape[-1])) if x.ndim == 4 else None
        x_recon = self._match_image_size(x_recon, target_size)

        # Compute sparsity penalty
        if self.sparsity_type == "l1":
            sparsity_loss = torch.mean(torch.abs(z))
        elif self.sparsity_type == "kl":
            # Average activation per unit
            rho_hat = torch.mean(torch.sigmoid(z), dim=0)
            rho = self.target_sparsity
            # KL divergence KL(rho || rho_hat)
            sparsity_loss = torch.sum(
                rho * torch.log(rho / (rho_hat + 1e-10))
                + (1 - rho) * torch.log((1 - rho) / (1 - rho_hat + 1e-10))
            )
        else:
            sparsity_loss = torch.tensor(0.0, device=z.device)

        return {
            "reconstruction": x_recon,
            "latent": z,
            "sparsity_loss": sparsity_loss,
        }
