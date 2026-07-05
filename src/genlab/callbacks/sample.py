"""Sample generation callback."""

from pathlib import Path

import torch

from genlab.callbacks.base import BaseCallback
from genlab.registries import CALLBACK_REGISTRY
from genlab.visualization import save_image_grid


@CALLBACK_REGISTRY.register("sample")
class SampleCallback(BaseCallback):
    """Callback for generating samples during training."""

    def __init__(
        self,
        sample_every_n_steps: int = 5000,
        num_samples: int = 64,
        nrow: int = 8,
    ):
        self.sample_every_n_steps = sample_every_n_steps
        self.num_samples = num_samples
        self.nrow = nrow

    def on_batch_end(self, trainer, batch, step: int) -> None:
        """Generate samples periodically."""
        if step % self.sample_every_n_steps == 0 and step > 0:
            self._generate_samples(trainer, step)

    def _generate_samples(self, trainer, step: int):
        """Generate and save samples."""
        samples_dir = Path(trainer.output_dir) / "samples"
        samples_dir.mkdir(parents=True, exist_ok=True)

        trainer.model.eval()

        with torch.no_grad():
            # Check if model has sample method
            if hasattr(trainer.model, "sample"):
                samples = trainer.model.sample(
                    num_samples=self.num_samples,
                    device=trainer.device,
                )

                # Denormalize if dataset has denormalize method
                if hasattr(trainer.train_dataloader.dataset, "denormalize"):
                    samples = trainer.train_dataloader.dataset.denormalize(samples)

                # Save grid
                save_path = samples_dir / f"samples_step_{step:08d}.png"
                save_image_grid(samples, save_path, nrow=self.nrow)

        trainer.model.train()
