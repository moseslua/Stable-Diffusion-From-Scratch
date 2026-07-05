"""DDPM and DDIM samplers."""

import torch
from torch import Tensor
from tqdm import tqdm

from genlab.registries import SAMPLER_REGISTRY
from genlab.schedulers.noise_scheduler import BaseNoiseScheduler


@SAMPLER_REGISTRY.register("ddpm")
class DDPMSampler:
    """DDPM ancestral sampling (stochastic)."""

    def __init__(
        self,
        noise_scheduler: BaseNoiseScheduler,
        num_steps: int = 1000,
        eta: float = 1.0,
        clip_sample: bool = True,
    ):
        self.noise_scheduler = noise_scheduler
        self.num_steps = num_steps
        self.eta = eta
        self.clip_sample = clip_sample

        # Create sampling timesteps
        self.timesteps = torch.linspace(
            noise_scheduler.num_train_timesteps - 1, 0, num_steps, dtype=torch.long
        )

    def sample(
        self,
        model,
        x_T: Tensor,
        conditioning: dict | None = None,
        show_progress: bool = True,
    ) -> Tensor:
        """Sample from noise using DDPM.

        Args:
            model: DDPM model
            x_T: Starting noise [B, C, H, W]
            conditioning: Optional conditioning
            show_progress: Show progress bar

        Returns:
            Generated samples [B, C, H, W]
        """
        device = x_T.device
        x_t = x_T

        timesteps = self.timesteps.to(device)
        iterator = tqdm(timesteps, desc="DDPM Sampling") if show_progress else timesteps

        model.eval()
        with torch.no_grad():
            for t in iterator:
                # Create batch of timesteps
                timestep = int(t.item())
                t_batch = torch.full((x_t.shape[0],), timestep, device=device, dtype=torch.long)

                # Predict noise
                model_output = model.unet(x_t, t_batch)

                # Convert to noise prediction if needed
                if model.prediction_type == "epsilon":
                    pred_noise = model_output
                elif model.prediction_type == "x0":
                    pred_x0 = model_output
                    pred_noise = model.predict_noise_from_x0(x_t, pred_x0, t_batch)
                elif model.prediction_type == "v":
                    pred_noise, _ = model.predict_noise_and_x0_from_v(x_t, model_output, t_batch)

                # Get x_0 prediction
                pred_x0 = model.predict_x0_from_noise(x_t, pred_noise, t_batch)

                if self.clip_sample:
                    pred_x0 = torch.clamp(pred_x0, -1.0, 1.0)

                # Get posterior mean
                if timestep > 0:
                    # Compute posterior mean using predicted x_0
                    posterior_mean, _, posterior_log_variance = (
                        self.noise_scheduler.q_posterior_mean_variance(pred_x0, x_t, t_batch)
                    )

                    # Add noise
                    noise = torch.randn_like(x_t)
                    posterior_variance = torch.exp(posterior_log_variance)
                    x_t = posterior_mean + torch.sqrt(posterior_variance) * noise * self.eta
                else:
                    # Final step
                    x_t = pred_x0

        return x_t


@SAMPLER_REGISTRY.register("ddim")
class DDIMSampler:
    """DDIM deterministic sampling (Song et al. 2020)."""

    def __init__(
        self,
        noise_scheduler: BaseNoiseScheduler,
        num_steps: int = 50,
        eta: float = 0.0,
        clip_sample: bool = True,
    ):
        self.noise_scheduler = noise_scheduler
        self.num_steps = num_steps
        self.eta = eta  # 0 = deterministic, 1 = stochastic (like DDPM)
        self.clip_sample = clip_sample

        # Create sampling timesteps (can be much fewer than training)
        self.timesteps = torch.linspace(
            noise_scheduler.num_train_timesteps - 1, 0, num_steps, dtype=torch.long
        )

    def sample(
        self,
        model,
        x_T: Tensor,
        conditioning: dict | None = None,
        show_progress: bool = True,
    ) -> Tensor:
        """Sample using DDIM.

        Args:
            model: DDPM model
            x_T: Starting noise [B, C, H, W]
            conditioning: Optional conditioning
            show_progress: Show progress bar

        Returns:
            Generated samples [B, C, H, W]
        """
        device = x_T.device
        x_t = x_T

        timesteps = self.timesteps.to(device)
        iterator = tqdm(timesteps, desc="DDIM Sampling") if show_progress else timesteps

        model.eval()
        with torch.no_grad():
            for i, t in enumerate(iterator):
                # Create batch of timesteps
                timestep = int(t.item())
                t_batch = torch.full((x_t.shape[0],), timestep, device=device, dtype=torch.long)

                # Predict noise
                model_output = model.unet(x_t, t_batch)

                # Convert to noise prediction if needed
                if model.prediction_type == "epsilon":
                    pred_noise = model_output
                elif model.prediction_type == "x0":
                    pred_x0 = model_output
                    pred_noise = model.predict_noise_from_x0(x_t, pred_x0, t_batch)
                elif model.prediction_type == "v":
                    pred_noise, _ = model.predict_noise_and_x0_from_v(x_t, model_output, t_batch)

                # Get x_0 prediction
                pred_x0 = model.predict_x0_from_noise(x_t, pred_noise, t_batch)

                if self.clip_sample:
                    pred_x0 = torch.clamp(pred_x0, -1.0, 1.0)

                # DDIM update rule
                # Get alphas
                alpha_prod_t = self.noise_scheduler._extract(
                    self.noise_scheduler.alphas_cumprod, t_batch, x_t.shape
                )

                if i < len(timesteps) - 1:
                    t_prev = timesteps[i + 1]
                    t_prev_batch = torch.full(
                        (x_t.shape[0],), int(t_prev.item()), device=device, dtype=torch.long
                    )
                    alpha_prod_t_prev = self.noise_scheduler._extract(
                        self.noise_scheduler.alphas_cumprod, t_prev_batch, x_t.shape
                    )
                else:
                    alpha_prod_t_prev = torch.ones_like(alpha_prod_t)

                # Compute variance
                beta_prod_t = 1 - alpha_prod_t
                beta_prod_t_prev = 1 - alpha_prod_t_prev

                # Previous sample mean
                x_t_prev_mean = (
                    torch.sqrt(alpha_prod_t_prev) * pred_x0
                    + torch.sqrt(beta_prod_t_prev - self.eta**2 * beta_prod_t) * pred_noise
                )

                # Add noise if eta > 0 (stochastic)
                if self.eta > 0 and i < len(timesteps) - 1:
                    noise = torch.randn_like(x_t)
                    variance = self.eta * torch.sqrt(beta_prod_t_prev / beta_prod_t * beta_prod_t)
                    x_t = x_t_prev_mean + variance * noise
                else:
                    x_t = x_t_prev_mean

        return x_t
