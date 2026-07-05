"""Test diffusion math correctness."""

import numpy as np
import pytest
import torch

from genlab.schedulers.noise_scheduler import CosineSchedule, LinearSchedule


def test_q_sample_forward_process():
    """Test that q_sample produces correct forward process."""
    scheduler = LinearSchedule(num_train_timesteps=1000)

    batch_size = 4
    channels = 3
    height = width = 32

    x_0 = torch.randn(batch_size, channels, height, width)
    t = torch.tensor([0, 250, 500, 999])
    noise = torch.randn_like(x_0)

    x_t = scheduler.q_sample(x_0, t, noise)

    # Check shape
    assert x_t.shape == x_0.shape

    sqrt_alphas = scheduler._extract(scheduler.sqrt_alphas_cumprod, t, x_0.shape)
    sqrt_one_minus = scheduler._extract(scheduler.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
    expected = sqrt_alphas * x_0 + sqrt_one_minus * noise
    assert torch.allclose(x_t, expected, atol=1e-6)

    # At t=T-1, x_t should be mostly noise
    # Check that variance is close to 1
    assert torch.abs(x_t[-1].std() - 1.0) < 0.3


def test_noise_schedule_monotonicity():
    """Test that alphas_cumprod decreases monotonically."""
    scheduler = LinearSchedule(num_train_timesteps=1000)

    alphas_cumprod = scheduler.alphas_cumprod

    # Check monotonically decreasing
    assert np.all(np.diff(alphas_cumprod) <= 0), "alphas_cumprod should decrease"

    # Check bounds
    assert alphas_cumprod[0] <= 1.0
    assert alphas_cumprod[-1] > 0


def test_beta_values_valid_range():
    """Test that beta values are in valid range."""
    scheduler = LinearSchedule(num_train_timesteps=1000)

    betas = scheduler.betas

    # Betas should be in (0, 1)
    assert np.all(betas > 0)
    assert np.all(betas < 1)


def test_cosine_schedule():
    """Test cosine schedule properties."""
    scheduler = CosineSchedule(num_train_timesteps=1000)

    # Check that it produces valid alphas
    assert scheduler.alphas_cumprod[0] <= 1.0
    assert scheduler.alphas_cumprod[-1] > 0
    assert np.all(np.diff(scheduler.alphas_cumprod) <= 0)


def test_posterior_mean_variance():
    """Test posterior q(x_{t-1} | x_t, x_0) computation."""
    scheduler = LinearSchedule(num_train_timesteps=1000)

    batch_size = 4
    x_0 = torch.randn(batch_size, 3, 32, 32)
    t = torch.tensor([100, 200, 300, 400])
    noise = torch.randn_like(x_0)

    x_t = scheduler.q_sample(x_0, t, noise)

    mean, variance, log_variance = scheduler.q_posterior_mean_variance(x_0, x_t, t)

    # Check shapes
    assert mean.shape == x_0.shape
    assert variance.shape == x_0.shape
    assert log_variance.shape == x_0.shape

    # Variance should be positive
    assert torch.all(variance > 0)


def test_extract_helper():
    """Test the _extract helper function."""
    scheduler = LinearSchedule(num_train_timesteps=1000)

    arr = scheduler.alphas_cumprod
    timesteps = torch.tensor([0, 100, 500, 999])
    broadcast_shape = (4, 3, 32, 32)

    extracted = scheduler._extract(arr, timesteps, broadcast_shape)

    # Check shape
    assert extracted.shape == (4, 1, 1, 1)

    assert torch.allclose(extracted[0], torch.tensor(arr[0]), atol=1e-6)


def test_linear_schedule_is_linear():
    """Test that linear schedule produces linear betas."""
    beta_start = 0.0001
    beta_end = 0.02
    num_timesteps = 1000

    scheduler = LinearSchedule(
        num_train_timesteps=num_timesteps, beta_start=beta_start, beta_end=beta_end
    )

    # Check first and last values
    assert np.isclose(scheduler.betas[0], beta_start, atol=1e-6)
    assert np.isclose(scheduler.betas[-1], beta_end, atol=1e-6)

    # Check linearity
    expected = np.linspace(beta_start, beta_end, num_timesteps)
    assert np.allclose(scheduler.betas, expected, atol=1e-6)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
