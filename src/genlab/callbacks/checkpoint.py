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
        monitor: str = "train/loss",
        mode: str = "min",
    ):
        self.save_every_n_steps = save_every_n_steps
        self.save_last = save_last
        self.save_best = save_best
        self.monitor = monitor
        self.mode = mode
        self.best_metric = float("inf") if mode == "min" else float("-inf")

    def on_checkpoint_load(self, trainer, metadata: dict) -> None:
        best_metric = metadata.get("best_metric")
        if best_metric is not None:
            self.best_metric = float(best_metric)

    def on_batch_end(self, trainer, batch, step: int) -> None:
        """Save checkpoint periodically."""
        if self.save_best:
            self._save_best_if_needed(trainer)
        if step % self.save_every_n_steps == 0 and step > 0:
            self._save_checkpoint(trainer, f"checkpoint_{step:08d}.pt")
            self._save_checkpoint(trainer, "latest.pt")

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
            best_metric=self.best_metric if self.best_metric not in {float("inf"), float("-inf")} else None,
        )

    def _save_best_if_needed(self, trainer) -> None:
        metrics = getattr(trainer, "latest_metrics", {})
        if self.monitor not in metrics:
            return
        metric = float(metrics[self.monitor])
        improved = metric < self.best_metric if self.mode == "min" else metric > self.best_metric
        if not improved:
            return
        self.best_metric = metric
        self._save_checkpoint(trainer, "best.pt")
