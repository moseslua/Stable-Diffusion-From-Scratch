"""Base trainer for all models."""

import json
import logging
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm

from genlab.registries import TRAINER_REGISTRY
from genlab.utils.checkpoint import load_checkpoint

logger = logging.getLogger(__name__)


def _notify_checkpoint_load(callbacks: list, trainer: Any, metadata: dict[str, Any]) -> None:
    for callback in callbacks:
        if hook := getattr(callback, "on_checkpoint_load", None):
            hook(trainer, metadata)


@TRAINER_REGISTRY.register("base")
class BaseTrainer:
    """Base trainer with full training loop."""

    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        optimizer: Optimizer,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader | None = None,
        device: str = "cuda",
        max_steps: int | None = None,
        max_epochs: int | None = None,
        gradient_accumulation_steps: int = 1,
        gradient_clip_norm: float | None = None,
        mixed_precision: bool = False,
        log_every_n_steps: int = 100,
        validate_every_n_steps: int = 5000,
        sample_every_n_steps: int = 5000,
        output_dir: Path = Path("outputs"),
        resume: str = "auto",
        callbacks: list | None = None,
        config: dict[str, Any] | None = None,
        metrics_path: Path | None = None,
        precision: str = "fp32",
        **kwargs,
    ):
        self.model = model.to(device)
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.device = device
        self.device_type = torch.device(device).type

        self.max_steps = max_steps
        self.max_epochs = max_epochs
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.gradient_clip_norm = gradient_clip_norm
        self.mixed_precision = mixed_precision
        self.precision = precision

        self.log_every_n_steps = log_every_n_steps
        self.validate_every_n_steps = validate_every_n_steps
        self.sample_every_n_steps = sample_every_n_steps

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = Path(metrics_path) if metrics_path is not None else self.output_dir / "metrics.jsonl"
        self.latest_metrics: dict[str, float] = {}

        self.callbacks = callbacks or []
        self.config = config
        self.global_step = 0
        self.current_epoch = 0

        # Mixed precision scaler
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.device_type == "cuda") if mixed_precision else None

        # Metrics storage
        self.train_metrics: dict[str, list[float]] = {}
        self.val_metrics: dict[str, list[float]] = {}

        # Resume from checkpoint
        if resume:
            self._try_resume(resume)

    def _try_resume(self, resume: str):
        """Try to resume from checkpoint."""
        if resume == "auto":
            # Look for latest checkpoint
            checkpoint_dir = self.output_dir / "checkpoints"
            if checkpoint_dir.exists():
                checkpoints = [checkpoint_dir / name for name in ("latest.pt", "last.pt", "best.pt")]
                checkpoints = [path for path in checkpoints if path.exists()]
                checkpoints.extend(checkpoint_dir.glob("checkpoint_*.pt"))
                if checkpoints:
                    self._load_checkpoint(max(checkpoints, key=lambda p: p.stat().st_mtime))
        elif resume != "false":
            # Load specific checkpoint
            self._load_checkpoint(Path(resume))

    def _load_checkpoint(self, checkpoint_path: Path):
        """Load checkpoint."""
        metadata = load_checkpoint(
            checkpoint_path,
            self.model,
            self.optimizer,
            device=self.device,
            expected_config=self.config,
        )
        self.global_step = metadata.get("step", 0)
        self.current_epoch = metadata.get("epoch", 0)
        _notify_checkpoint_load(self.callbacks, self, metadata)
        logger.info(f"Resumed from step {self.global_step}, epoch {self.current_epoch}")

    def train(self):
        """Main training loop."""
        logger.info("Starting training...")

        # Callback: on_train_start
        for callback in self.callbacks:
            if hasattr(callback, "on_train_start"):
                callback.on_train_start(self)

        try:
            if self.max_epochs:
                for epoch in range(self.current_epoch, self.max_epochs):
                    self.current_epoch = epoch
                    self._train_epoch()
                    if self.max_steps and self.global_step >= self.max_steps:
                        break
            elif self.max_steps is None:
                self._train_epoch()
            else:
                # Train by steps
                while self.global_step < self.max_steps:
                    self._train_epoch()
                    if self.global_step >= self.max_steps:
                        break

        except KeyboardInterrupt:
            logger.info("Training interrupted by user")

        # Callback: on_train_end
        for callback in self.callbacks:
            if hasattr(callback, "on_train_end"):
                callback.on_train_end(self)

        logger.info("Training complete")

    def _train_epoch(self):
        """Train one epoch."""
        self.model.train()

        # Callback: on_epoch_start
        for callback in self.callbacks:
            if hasattr(callback, "on_epoch_start"):
                callback.on_epoch_start(self, self.current_epoch)

        pbar = tqdm(self.train_dataloader, desc=f"Epoch {self.current_epoch}")

        for _batch_idx, batch in enumerate(pbar):
            # Move batch to device
            batch = self._batch_to_device(batch)

            # Callback: on_batch_start
            for callback in self.callbacks:
                if hasattr(callback, "on_batch_start"):
                    callback.on_batch_start(self, batch, self.global_step)

            # Training step
            loss_dict = self._training_step(batch)

            # Update progress bar
            pbar.set_postfix(loss=f"{loss_dict['loss'].item():.4f}")

            # Log metrics
            if self.global_step % self.log_every_n_steps == 0:
                self._log_metrics(loss_dict, "train")

            # Validation
            if self.val_dataloader and self.global_step % self.validate_every_n_steps == 0:
                self._validate()

            # Callback: on_batch_end
            for callback in self.callbacks:
                if hasattr(callback, "on_batch_end"):
                    callback.on_batch_end(self, batch, self.global_step)

            self.global_step += 1

            if self.max_steps and self.global_step >= self.max_steps:
                break

        # Callback: on_epoch_end
        for callback in self.callbacks:
            if hasattr(callback, "on_epoch_end"):
                callback.on_epoch_end(self, self.current_epoch)

    def _training_step(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Single training step.

        Args:
            batch: Batch of data

        Returns:
            Dictionary of losses
        """
        # Forward pass
        if self.mixed_precision:
            scaler = self.scaler
            if scaler is None:
                raise RuntimeError("Mixed precision requires an initialized GradScaler")
            autocast_dtype = torch.float16 if self.precision == "fp16-mixed" else torch.bfloat16
            with torch.autocast(device_type=self.device_type, dtype=autocast_dtype):
                model_output = self.model(batch)
                loss_dict = cast(dict[str, torch.Tensor], self.loss_fn(model_output, batch, self.global_step))
        else:
            model_output = self.model(batch)
            loss_dict = cast(dict[str, torch.Tensor], self.loss_fn(model_output, batch, self.global_step))

        loss = loss_dict["loss"]

        # Backward pass
        if self.mixed_precision:
            scaler = self.scaler
            if scaler is None:
                raise RuntimeError("Mixed precision requires an initialized GradScaler")
            scaler.scale(loss).backward()

            # Gradient clipping
            if self.gradient_clip_norm:
                scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_norm)

            # Optimizer step
            if (self.global_step + 1) % self.gradient_accumulation_steps == 0:
                scaler.step(self.optimizer)
                scaler.update()
                self.optimizer.zero_grad()
        else:
            loss.backward()

            # Gradient clipping
            if self.gradient_clip_norm:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_norm)

            # Optimizer step
            if (self.global_step + 1) % self.gradient_accumulation_steps == 0:
                self.optimizer.step()
                self.optimizer.zero_grad()

        return loss_dict

    def _validate(self):
        """Run validation."""
        if not self.val_dataloader:
            return

        self.model.eval()
        val_losses = []

        with torch.no_grad():
            for batch in self.val_dataloader:
                batch = self._batch_to_device(batch)
                model_output = self.model(batch)
                loss_dict = self.loss_fn(model_output, batch, self.global_step)
                val_losses.append(loss_dict["loss"].item())

        avg_val_loss = sum(val_losses) / len(val_losses)
        logger.info(f"Validation loss: {avg_val_loss:.4f}")

        self.model.train()

    def _log_metrics(self, metrics: dict[str, torch.Tensor], prefix: str):
        """Log metrics."""
        for key, value in metrics.items():
            metric_value: float
            if isinstance(value, torch.Tensor):
                metric_value = float(value.item())
            else:
                metric_value = float(value)
            metric_name = f"{prefix}/{key}"
            if metric_name not in self.train_metrics:
                self.train_metrics[metric_name] = []
            self.train_metrics[metric_name].append(metric_value)
            self.latest_metrics[metric_name] = metric_value
        self._write_metrics(prefix)

    def _write_metrics(self, prefix: str) -> None:
        record = {
            "step": self.global_step,
            "epoch": self.current_epoch,
            "prefix": prefix,
            "metrics": dict(self.latest_metrics),
        }
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    def _batch_to_device(self, batch):
        """Move batch to device."""
        if isinstance(batch, dict):
            return {
                k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()
            }
        elif isinstance(batch, (list, tuple)):
            # Handle tuple/list batches
            if len(batch) == 2:
                # (data, labels)
                data, labels = batch
                return {
                    "data": data.to(self.device) if isinstance(data, torch.Tensor) else data,
                    "label": labels.to(self.device) if isinstance(labels, torch.Tensor) else labels,
                }
            else:
                return {
                    i: item.to(self.device) if isinstance(item, torch.Tensor) else item
                    for i, item in enumerate(batch)
                }
        else:
            return batch.to(self.device) if isinstance(batch, torch.Tensor) else batch
