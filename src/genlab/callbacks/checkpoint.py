"""Checkpoint callback."""

from pathlib import Path

from genlab.callbacks.base import BaseCallback
from genlab.registries import CALLBACK_REGISTRY
from genlab.utils.checkpoint import save_checkpoint


@CALLBACK_REGISTRY.register("checkpoint")
class CheckpointCallback(BaseCallback):
    """Callback for saving checkpoints."""

    def __init__(
        self,
        save_every_n_steps: int = 10000,
        save_last: bool = True,
        save_best: bool = True,
        monitor: str = "loss",
        mode: str = "min",
    ):
        self.save_every_n_steps = save_every_n_steps
        self.save_last = save_last
        self.save_best = save_best
        self.monitor = monitor
        self.mode = mode
        self.best_metric = float("inf") if mode == "min" else float("-inf")

    def on_batch_end(self, trainer, batch, step: int) -> None:
        """Save checkpoint periodically."""
        if step % self.save_every_n_steps == 0 and step > 0:
            self._save_checkpoint(trainer, f"checkpoint_{step:08d}.pt")

    def on_train_end(self, trainer) -> None:
        """Save final checkpoint."""
        if self.save_last:
            self._save_checkpoint(trainer, "last.pt")

    def _save_checkpoint(self, trainer, filename: str):
        """Save checkpoint to disk."""
        checkpoint_dir = Path(trainer.output_dir) / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_path = checkpoint_dir / filename

        # Get EMA model if available
        ema_model = None
        for callback in trainer.callbacks:
            if hasattr(callback, "get_ema_model"):
                ema_model = callback.get_ema_model()
                break

        save_checkpoint(
            checkpoint_path,
            trainer.model,
            trainer.optimizer,
            step=trainer.global_step,
            epoch=trainer.current_epoch,
            config=getattr(trainer, "config", None),
            ema_model=ema_model,
        )
