"""EMA (Exponential Moving Average) callback."""

from copy import deepcopy

import torch
import torch.nn as nn

from genlab.callbacks.base import BaseCallback
from genlab.registries import CALLBACK_REGISTRY


@CALLBACK_REGISTRY.register("ema")
class EMACallback(BaseCallback):
    """Exponential Moving Average of model weights."""

    def __init__(
        self,
        decay: float = 0.9999,
        update_every: int = 1,
        enabled: bool = True,
    ):
        self.decay = decay
        self.update_every = update_every
        self.enabled = enabled
        self.ema_model: nn.Module | None = None
        self.steps = 0

    def on_train_start(self, trainer) -> None:
        """Initialize EMA model."""
        if not self.enabled:
            return

        self.ema_model = deepcopy(trainer.model).to(trainer.device)
        self.ema_model.eval()

        # Disable gradients for EMA model
        for param in self.ema_model.parameters():
            param.requires_grad = False

    def on_batch_end(self, trainer, batch, step: int) -> None:
        """Update EMA weights."""
        if not self.enabled or self.ema_model is None:
            return

        self.steps += 1
        if self.steps % self.update_every != 0:
            return

        # Update EMA weights
        with torch.no_grad():
            for ema_param, model_param in zip(
                self.ema_model.parameters(), trainer.model.parameters(), strict=True
            ):
                ema_param.mul_(self.decay).add_(model_param.detach(), alpha=1 - self.decay)
            for (ema_name, ema_buffer), (model_name, model_buffer) in zip(
                self.ema_model.named_buffers(),
                trainer.model.named_buffers(),
                strict=True,
            ):
                if ema_name != model_name:
                    raise RuntimeError(
                        f"EMA buffer mismatch: expected {ema_name}, got {model_name}"
                    )
                if torch.is_floating_point(ema_buffer):
                    ema_buffer.mul_(self.decay).add_(model_buffer.detach(), alpha=1 - self.decay)
                else:
                    ema_buffer.copy_(model_buffer)

    def get_ema_model(self) -> nn.Module | None:
        """Get EMA model."""
        return self.ema_model
