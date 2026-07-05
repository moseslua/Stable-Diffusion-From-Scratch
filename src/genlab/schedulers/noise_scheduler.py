"""Noise schedulers for diffusion models."""

import math
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from genlab.registries import GENERATIVE_SCHEDULER_REGISTRY

FloatArray = NDArray[np.floating[Any]]


class BaseNoiseScheduler:
    """Base class for noise schedulers."""

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        clip_sample: bool = True,
    ):
        self.num_train_timesteps = num_train_timesteps
        self.clip_sample = clip_sample

        self.betas: FloatArray = np.empty(0, dtype=np.float32)
        self.alphas: FloatArray = np.empty(0, dtype=np.float32)
        self.alphas_cumprod: FloatArray = np.empty(0, dtype=np.float32)
        self.alphas_cumprod_prev: FloatArray = np.empty(0, dtype=np.float32)

        # Cache for device-specific tensors to avoid repeated numpy->torch conversions
        self._tensor_cache: dict[tuple[int, str], Tensor] = {}
        self.sqrt_alphas_cumprod: FloatArray = np.empty(0, dtype=np.float32)
        self.sqrt_one_minus_alphas_cumprod: FloatArray = np.empty(0, dtype=np.float32)
        self.sqrt_recip_alphas_cumprod: FloatArray = np.empty(0, dtype=np.float32)
        self.sqrt_recipm1_alphas_cumprod: FloatArray = np.empty(0, dtype=np.float32)
        self.posterior_variance: FloatArray = np.empty(0, dtype=np.float32)
        self.posterior_log_variance_clipped: FloatArray = np.empty(0, dtype=np.float32)
        self.posterior_mean_coef1: FloatArray = np.empty(0, dtype=np.float32)
        self.posterior_mean_coef2: FloatArray = np.empty(0, dtype=np.float32)

    def _setup_schedule(self):
        """Setup alpha schedules - must be called after betas are set."""
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = np.cumprod(self.alphas, axis=0)
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])

        # Calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod - 1)

        # Calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_log_variance_clipped = np.log(np.maximum(self.posterior_variance, 1e-20))
        self.posterior_mean_coef1 = (
            self.betas * np.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev) * np.sqrt(self.alphas) / (1.0 - self.alphas_cumprod)
        )

    def q_sample(
        self,
        x_start: Tensor,
        t: Tensor,
        noise: Tensor | None = None,
    ) -> Tensor:
        """Sample from q(x_t | x_0).

        Args:
            x_start: Clean images [B, C, H, W]
            t: Timesteps [B]
            noise: Optional noise [B, C, H, W]

        Returns:
            Noisy images x_t [B, C, H, W]
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alphas_cumprod_t = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape
        )

        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def q_posterior_mean_variance(
        self,
        x_start: Tensor,
        x_t: Tensor,
        t: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute mean and variance of posterior q(x_{t-1} | x_t, x_0).

        Args:
            x_start: Clean images [B, C, H, W]
            x_t: Noisy images [B, C, H, W]
            t: Timesteps [B]

        Returns:
            mean, variance, log_variance
        """
        posterior_mean = (
            self._extract(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + self._extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = self._extract(self.posterior_variance, t, x_t.shape).expand_as(x_t)
        posterior_log_variance = self._extract(
            self.posterior_log_variance_clipped, t, x_t.shape
        ).expand_as(x_t)

        return posterior_mean, posterior_variance, posterior_log_variance

    def _extract(self, arr: FloatArray, timesteps: Tensor, broadcast_shape: tuple) -> Tensor:
        """Extract values from array at timesteps and reshape for broadcasting.

        Uses caching to avoid repeated numpy->torch->device conversions for the same array.

        Args:
            arr: Array to extract from
            timesteps: Timestep indices [B]
            broadcast_shape: Shape to broadcast to

        Returns:
            Extracted values [B, 1, 1, 1]
        """
        # Create cache key: (array_id, device_str)
        cache_key = (id(arr), str(timesteps.device))

        # Check cache
        if cache_key not in self._tensor_cache:
            self._tensor_cache[cache_key] = torch.from_numpy(arr).to(
                device=timesteps.device, dtype=torch.float32
            )

        arr_tensor = self._tensor_cache[cache_key]
        res = arr_tensor[timesteps]
        while len(res.shape) < len(broadcast_shape):
            res = res[..., None]
        return res


@GENERATIVE_SCHEDULER_REGISTRY.register("linear")
class LinearSchedule(BaseNoiseScheduler):
    """Linear beta schedule."""

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        **kwargs,
    ):
        super().__init__(num_train_timesteps, **kwargs)
        self.beta_start = beta_start
        self.beta_end = beta_end

        # Linear schedule
        self.betas = np.linspace(beta_start, beta_end, num_train_timesteps, dtype=np.float32)
        self._setup_schedule()


@GENERATIVE_SCHEDULER_REGISTRY.register("cosine")
class CosineSchedule(BaseNoiseScheduler):
    """Cosine beta schedule (Nichol & Dhariwal 2021).

    This gives better SNR distribution across timesteps.
    """

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        s: float = 0.008,
        **kwargs,
    ):
        super().__init__(num_train_timesteps, **kwargs)
        self.s = s

        # Cosine schedule for alphas_cumprod
        timesteps = np.arange(num_train_timesteps + 1, dtype=np.float32)
        alphas_cumprod = (
            np.cos(((timesteps / num_train_timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        )
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]

        # Convert to betas
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        self.betas = np.clip(betas, 0, 0.999)

        self._setup_schedule()


@GENERATIVE_SCHEDULER_REGISTRY.register("quadratic")
class QuadraticSchedule(BaseNoiseScheduler):
    """Quadratic beta schedule."""

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        **kwargs,
    ):
        super().__init__(num_train_timesteps, **kwargs)

        # Quadratic schedule
        betas_linear = np.linspace(
            beta_start**0.5, beta_end**0.5, num_train_timesteps, dtype=np.float32
        )
        self.betas = betas_linear**2
        self._setup_schedule()


@GENERATIVE_SCHEDULER_REGISTRY.register("sigmoid")
class SigmoidSchedule(BaseNoiseScheduler):
    """Sigmoid beta schedule."""

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        **kwargs,
    ):
        super().__init__(num_train_timesteps, **kwargs)

        # Sigmoid schedule
        timesteps = np.linspace(-6, 6, num_train_timesteps, dtype=np.float32)
        sigmoid = 1 / (1 + np.exp(-timesteps))
        betas = (sigmoid - sigmoid.min()) / (sigmoid.max() - sigmoid.min())
        self.betas = betas * (beta_end - beta_start) + beta_start
        self._setup_schedule()
