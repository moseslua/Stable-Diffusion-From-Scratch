"""Test VAE KL divergence."""

import pytest
import torch

from genlab.losses.vae_loss import kl_divergence


def test_kl_divergence_zero_for_standard_normal():
    """KL divergence should be zero when mu=0 and logvar=0 (standard normal)."""
    batch_size = 16
    latent_dim = 128

    mu = torch.zeros(batch_size, latent_dim)
    logvar = torch.zeros(batch_size, latent_dim)

    kl = kl_divergence(mu, logvar)

    # KL should be close to zero
    assert torch.allclose(kl, torch.zeros_like(kl), atol=1e-5)


def test_kl_divergence_positive():
    """KL divergence should be non-negative."""
    batch_size = 16
    latent_dim = 128

    mu = torch.randn(batch_size, latent_dim)
    logvar = torch.randn(batch_size, latent_dim)

    kl = kl_divergence(mu, logvar)

    assert torch.all(kl >= 0), "KL divergence must be non-negative"


def test_kl_divergence_known_value():
    """Test KL divergence against known analytical result."""
    # For N(mu, sigma^2) vs N(0, 1):
    # KL = 0.5 * (sigma^2 + mu^2 - 1 - log(sigma^2))

    mu = torch.tensor([[1.0, 0.0]])
    logvar = torch.tensor([[0.0, 0.0]])  # sigma = 1

    kl = kl_divergence(mu, logvar)

    # Expected: 0.5 * (1 + 1 - 1 - 0) + 0.5 * (1 + 0 - 1 - 0) = 0.5
    expected = 0.5

    assert torch.allclose(kl, torch.tensor([expected]), atol=1e-5)


def test_kl_free_bits():
    """Test free bits mechanism."""
    batch_size = 16
    latent_dim = 128
    free_bits = 0.1

    mu = torch.zeros(batch_size, latent_dim)
    logvar = torch.zeros(batch_size, latent_dim)

    kl = kl_divergence(mu, logvar, free_bits=free_bits)

    # With free bits, KL should be at least free_bits * latent_dim
    expected_min = free_bits * latent_dim
    assert torch.all(kl >= expected_min)


def test_reparameterization_gradient_flow():
    """Test that gradients flow through reparameterization trick."""
    from genlab.models.vae import reparameterize

    mu = torch.randn(8, 64, requires_grad=True)
    logvar = torch.randn(8, 64, requires_grad=True)

    z = reparameterize(mu, logvar)
    loss = z.sum()
    loss.backward()

    # Check gradients exist
    assert mu.grad is not None
    assert logvar.grad is not None
    assert not torch.all(mu.grad == 0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
