"""Visualization utilities for generative models."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.utils as vutils

__all__ = [
    "plot_interpolation_grid",
    "plot_latent_space_2d",
    "plot_noise_schedule",
    "plot_reconstruction_grid",
    "plot_score_field_2d",
    "plot_training_curves",
    "save_image_grid",
]


def save_image_grid(
    images: torch.Tensor,
    path: Path,
    nrow: int = 8,
    normalize: bool = True,
    value_range: tuple[float, float] | None = None,
) -> None:
    """Save a grid of images.

    Args:
        images: Tensor of shape [B, C, H, W]
        path: Path to save image
        nrow: Number of images per row
        normalize: Whether to normalize images to [0, 1]
        value_range: Range for normalization (min, max)
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    vutils.save_image(
        images,
        path,
        nrow=nrow,
        normalize=normalize,
        value_range=value_range,
    )


def plot_reconstruction_grid(
    originals: torch.Tensor,
    reconstructions: torch.Tensor,
    path: Path,
    num_samples: int = 8,
) -> None:
    """Plot original and reconstructed images side by side.

    Args:
        originals: Original images [B, C, H, W]
        reconstructions: Reconstructed images [B, C, H, W]
        path: Path to save figure
        num_samples: Number of samples to plot
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    num_samples = min(num_samples, originals.shape[0])

    fig, axes = plt.subplots(2, num_samples, figsize=(num_samples * 2, 4))

    for i in range(num_samples):
        # Original
        img = originals[i].detach().cpu()
        if img.shape[0] == 1:  # Grayscale
            axes[0, i].imshow(img.squeeze(), cmap="gray")
        else:  # RGB
            axes[0, i].imshow(img.permute(1, 2, 0))
        axes[0, i].axis("off")
        if i == 0:
            axes[0, i].set_ylabel("Original", fontsize=12)

        # Reconstruction
        img = reconstructions[i].detach().cpu()
        if img.shape[0] == 1:  # Grayscale
            axes[1, i].imshow(img.squeeze(), cmap="gray")
        else:  # RGB
            axes[1, i].imshow(img.permute(1, 2, 0))
        axes[1, i].axis("off")
        if i == 0:
            axes[1, i].set_ylabel("Reconstructed", fontsize=12)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_latent_space_2d(
    latents: np.ndarray,
    labels: np.ndarray | None = None,
    path: Path | None = None,
    title: str = "Latent Space",
) -> None:
    """Plot 2D latent space.

    Args:
        latents: Latent vectors [N, 2]
        labels: Optional labels for coloring [N]
        path: Path to save figure (if None, display)
        title: Plot title
    """
    assert latents.shape[1] == 2, "Latents must be 2D"

    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 8))

    if labels is not None:
        scatter = plt.scatter(
            latents[:, 0],
            latents[:, 1],
            c=labels,
            cmap="tab10",
            alpha=0.6,
            s=10,
        )
        plt.colorbar(scatter, label="Class")
    else:
        plt.scatter(latents[:, 0], latents[:, 1], alpha=0.6, s=10)

    plt.xlabel("Latent Dimension 1")
    plt.ylabel("Latent Dimension 2")
    plt.title(title)
    plt.grid(True, alpha=0.3)

    if path is not None:
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_training_curves(
    metrics: dict,
    path: Path,
    title: str = "Training Curves",
) -> None:
    """Plot training curves.

    Args:
        metrics: Dictionary of metric lists {name: [values]}
        path: Path to save figure
        title: Plot title
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    num_metrics = len(metrics)
    fig, axes = plt.subplots(num_metrics, 1, figsize=(10, 3 * num_metrics))

    if num_metrics == 1:
        axes = [axes]

    for ax, (name, values) in zip(axes, metrics.items(), strict=False):
        ax.plot(values)
        ax.set_ylabel(name)
        ax.set_xlabel("Step")
        ax.grid(True, alpha=0.3)

    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_noise_schedule(
    betas: np.ndarray,
    alphas: np.ndarray,
    alphas_cumprod: np.ndarray,
    path: Path,
) -> None:
    """Plot diffusion noise schedule.

    Args:
        betas: Beta values [T]
        alphas: Alpha values [T]
        alphas_cumprod: Cumulative product of alphas [T]
        path: Path to save figure
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    timesteps = np.arange(len(betas))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Beta schedule
    axes[0, 0].plot(timesteps, betas)
    axes[0, 0].set_xlabel("Timestep")
    axes[0, 0].set_ylabel("β_t")
    axes[0, 0].set_title("Beta Schedule")
    axes[0, 0].grid(True, alpha=0.3)

    # Alpha schedule
    axes[0, 1].plot(timesteps, alphas)
    axes[0, 1].set_xlabel("Timestep")
    axes[0, 1].set_ylabel("α_t")
    axes[0, 1].set_title("Alpha Schedule")
    axes[0, 1].grid(True, alpha=0.3)

    # Cumulative alpha
    axes[1, 0].plot(timesteps, alphas_cumprod)
    axes[1, 0].set_xlabel("Timestep")
    axes[1, 0].set_ylabel("ᾱ_t")
    axes[1, 0].set_title("Cumulative Alpha (ᾱ_t)")
    axes[1, 0].grid(True, alpha=0.3)

    # Signal-to-noise ratio
    snr = alphas_cumprod / (1 - alphas_cumprod)
    axes[1, 1].plot(timesteps, np.log(snr))
    axes[1, 1].set_xlabel("Timestep")
    axes[1, 1].set_ylabel("log(SNR)")
    axes[1, 1].set_title("Signal-to-Noise Ratio (log scale)")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_score_field_2d(
    score_fn,
    xlim: tuple[float, float] = (-3, 3),
    ylim: tuple[float, float] = (-3, 3),
    grid_size: int = 20,
    path: Path | None = None,
    title: str = "Score Field",
) -> None:
    """Plot 2D score field as vector field.

    Args:
        score_fn: Function that takes [N, 2] tensor and returns [N, 2] scores
        xlim: X-axis limits
        ylim: Y-axis limits
        grid_size: Number of grid points per dimension
        path: Path to save figure
        title: Plot title
    """
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)

    x = np.linspace(xlim[0], xlim[1], grid_size)
    y = np.linspace(ylim[0], ylim[1], grid_size)
    X, Y = np.meshgrid(x, y)

    points = np.stack([X.ravel(), Y.ravel()], axis=1)
    points_tensor = torch.from_numpy(points).float()

    with torch.no_grad():
        scores = score_fn(points_tensor).cpu().numpy()

    U = scores[:, 0].reshape(grid_size, grid_size)
    V = scores[:, 1].reshape(grid_size, grid_size)

    plt.figure(figsize=(10, 10))
    plt.quiver(X, Y, U, V, alpha=0.6)
    plt.xlabel("x₁")
    plt.ylabel("x₂")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.axis("equal")

    if path is not None:
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_interpolation_grid(
    model,
    z1: torch.Tensor,
    z2: torch.Tensor,
    num_steps: int = 10,
    path: Path | None = None,
) -> None:
    """Plot linear interpolation between two latent vectors.

    Args:
        model: Decoder model
        z1: Start latent vector [1, D]
        z2: End latent vector [1, D]
        num_steps: Number of interpolation steps
        path: Path to save figure
    """
    if path is None:
        raise ValueError("path is required to save interpolation grid")

    path.parent.mkdir(parents=True, exist_ok=True)

    alphas = torch.linspace(0, 1, num_steps).to(z1.device)

    interpolated = []
    with torch.no_grad():
        for alpha in alphas:
            z = (1 - alpha) * z1 + alpha * z2
            img = model(z)
            interpolated.append(img)

    images = torch.cat(interpolated, dim=0)

    save_image_grid(images, path, nrow=num_steps)
