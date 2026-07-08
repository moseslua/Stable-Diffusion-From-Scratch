"""DDPM (Denoising Diffusion Probabilistic Models)."""

import torch
import torch.nn as nn
from torch import Tensor

from genlab.models.unet import UNet
from genlab.registries import MODEL_REGISTRY
from genlab.schedulers.noise_scheduler import BaseNoiseScheduler, LinearSchedule
from genlab.utils.batch import get_batch_input


@MODEL_REGISTRY.register("ddpm")
class DDPM(nn.Module):
    """DDPM model wrapper around UNet."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 128,
        channel_mults: list[int] | None = None,
        num_res_blocks: int = 2,
        attention_resolutions: list[int] | None = None,
        dropout: float = 0.1,
        num_groups: int = 32,
        num_train_timesteps: int = 1000,
        image_size: int = 32,
        prediction_type: str = "epsilon",  # epsilon, x0, v
        variance_type: str = "fixed_small",
        beta_schedule: str = "linear",
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        schedule_offset: float = 0.008,
        clip_sample: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.prediction_type = prediction_type
        self.variance_type = variance_type
        self.num_train_timesteps = num_train_timesteps
        self.image_size = image_size
        self.clip_sample = clip_sample
        self.model_type = "ddpm"
        channel_mults = channel_mults or [1, 2, 2, 4]
        attention_resolutions = attention_resolutions or [16]

        # UNet backbone
        self.unet = UNet(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            channel_mults=channel_mults,
            num_res_blocks=num_res_blocks,
            attention_resolutions=attention_resolutions,
            image_size=image_size,
            dropout=dropout,
            num_groups=num_groups,
        )

        # Noise scheduler
        if beta_schedule == "linear":
            self.noise_scheduler: BaseNoiseScheduler = LinearSchedule(
                num_train_timesteps,
                beta_start=beta_start,
                beta_end=beta_end,
                clip_sample=clip_sample,
            )
        elif beta_schedule == "cosine":
            from genlab.schedulers.noise_scheduler import CosineSchedule

            self.noise_scheduler = CosineSchedule(
                num_train_timesteps,
                s=schedule_offset,
                clip_sample=clip_sample,
            )
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")

    def predict_noise_from_x0(self, x_t: Tensor, x_0: Tensor, t: Tensor) -> Tensor:
        """Convert x0 prediction to noise prediction.

        x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon
        => epsilon = (x_t - sqrt(alpha_bar_t) * x_0) / sqrt(1 - alpha_bar_t)

        Args:
            x_t: Noisy image [B, C, H, W]
            x_0: Predicted clean image [B, C, H, W]
            t: Timesteps [B]

        Returns:
            Predicted noise [B, C, H, W]
        """
        sqrt_alphas_cumprod_t = self.noise_scheduler._extract(
            self.noise_scheduler.sqrt_alphas_cumprod, t, x_t.shape
        )
        sqrt_one_minus_alphas_cumprod_t = self.noise_scheduler._extract(
            self.noise_scheduler.sqrt_one_minus_alphas_cumprod, t, x_t.shape
        )

        epsilon = (x_t - sqrt_alphas_cumprod_t * x_0) / sqrt_one_minus_alphas_cumprod_t
        return epsilon

    def predict_x0_from_noise(self, x_t: Tensor, noise: Tensor, t: Tensor) -> Tensor:
        """Convert noise prediction to x0 prediction.

        x_0 = (x_t - sqrt(1 - alpha_bar_t) * epsilon) / sqrt(alpha_bar_t)

        Args:
            x_t: Noisy image [B, C, H, W]
            noise: Predicted noise [B, C, H, W]
            t: Timesteps [B]

        Returns:
            Predicted clean image [B, C, H, W]
        """
        sqrt_recip_alphas_cumprod_t = self.noise_scheduler._extract(
            self.noise_scheduler.sqrt_recip_alphas_cumprod, t, x_t.shape
        )
        sqrt_recipm1_alphas_cumprod_t = self.noise_scheduler._extract(
            self.noise_scheduler.sqrt_recipm1_alphas_cumprod, t, x_t.shape
        )

        x_0 = sqrt_recip_alphas_cumprod_t * x_t - sqrt_recipm1_alphas_cumprod_t * noise
        return x_0

    def predict_v(self, x_0: Tensor, noise: Tensor, t: Tensor) -> Tensor:
        """Compute v-prediction from x0 and noise.

        v = sqrt(alpha_bar_t) * noise - sqrt(1 - alpha_bar_t) * x_0

        Args:
            x_0: Clean image [B, C, H, W]
            noise: Noise [B, C, H, W]
            t: Timesteps [B]

        Returns:
            v-prediction [B, C, H, W]
        """
        sqrt_alphas_cumprod_t = self.noise_scheduler._extract(
            self.noise_scheduler.sqrt_alphas_cumprod, t, x_0.shape
        )
        sqrt_one_minus_alphas_cumprod_t = self.noise_scheduler._extract(
            self.noise_scheduler.sqrt_one_minus_alphas_cumprod, t, x_0.shape
        )

        v = sqrt_alphas_cumprod_t * noise - sqrt_one_minus_alphas_cumprod_t * x_0
        return v

    def predict_noise_and_x0_from_v(
        self, x_t: Tensor, v: Tensor, t: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Convert v-prediction to noise and x0 predictions.

        Args:
            x_t: Noisy image [B, C, H, W]
            v: v-prediction [B, C, H, W]
            t: Timesteps [B]

        Returns:
            noise, x_0
        """
        sqrt_alphas_cumprod_t = self.noise_scheduler._extract(
            self.noise_scheduler.sqrt_alphas_cumprod, t, x_t.shape
        )
        sqrt_one_minus_alphas_cumprod_t = self.noise_scheduler._extract(
            self.noise_scheduler.sqrt_one_minus_alphas_cumprod, t, x_t.shape
        )

        x_0 = sqrt_alphas_cumprod_t * x_t - sqrt_one_minus_alphas_cumprod_t * v
        noise = sqrt_one_minus_alphas_cumprod_t * x_t + sqrt_alphas_cumprod_t * v

        return noise, x_0

    def forward(self, batch: dict[str, Tensor], **kwargs) -> dict[str, Tensor]:
        """Training forward pass.

        Args:
            batch: Dictionary with 'image'

        Returns:
            Dictionary with predictions and targets
        """
        x_0 = get_batch_input(batch)
        device = x_0.device
        B = x_0.shape[0]

        # Sample random timesteps
        t = torch.randint(0, self.num_train_timesteps, (B,), device=device, dtype=torch.long)

        # Sample noise
        noise = torch.randn_like(x_0)

        # Add noise to images (forward diffusion)
        x_t = self.noise_scheduler.q_sample(x_0, t, noise)

        # Predict
        model_output = self.unet(x_t, t)

        # Prepare output based on prediction type
        if self.prediction_type == "epsilon":
            pred_noise = model_output
            pred_x0 = self.predict_x0_from_noise(x_t, pred_noise, t)
            target = noise
        elif self.prediction_type == "x0":
            pred_x0 = model_output
            pred_noise = self.predict_noise_from_x0(x_t, pred_x0, t)
            target = x_0
        elif self.prediction_type == "v":
            v = model_output
            pred_noise, pred_x0 = self.predict_noise_and_x0_from_v(x_t, v, t)
            target = self.predict_v(x_0, noise, t)
        else:
            raise ValueError(f"Unknown prediction type: {self.prediction_type}")

        return {
            "model_output": model_output,
            "target": target,
            "pred_noise": pred_noise,
            "pred_x0": pred_x0,
            "x_t": x_t,
            "t": t,
            "noise": noise,
            "x_0": x_0,
        }

    def sample(
        self,
        num_samples: int,
        device: str = "cpu",
        sampler_type: str = "ddpm",
        num_steps: int = 1000,
        **kwargs,
    ) -> Tensor:
        """Generate samples.

        Args:
            num_samples: Number of samples
            device: Device to generate on
            sampler_type: Type of sampler ('ddpm' or 'ddim')
            num_steps: Number of sampling steps

        Returns:
            Generated samples [num_samples, C, H, W]
        """
        from genlab.samplers.ddpm_sampler import DDIMSampler, DDPMSampler

        if sampler_type == "ddpm":
            sampler: DDPMSampler | DDIMSampler = DDPMSampler(self.noise_scheduler, num_steps)
        elif sampler_type == "ddim":
            sampler = DDIMSampler(self.noise_scheduler, num_steps)
        else:
            raise ValueError(f"Unknown sampler type: {sampler_type}")

        # Sample from noise
        shape = (num_samples, self.unet.in_channels, self.image_size, self.image_size)
        x_T = torch.randn(shape, device=device)

        samples = sampler.sample(self, x_T)
        return samples
