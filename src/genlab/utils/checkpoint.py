"""Checkpointing utilities."""

import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import Optimizer

logger = logging.getLogger(__name__)


def read_checkpoint(path: Path, device: str = "cpu") -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)

    if not isinstance(checkpoint, dict):
        raise ValueError(f"Checkpoint must be a dictionary, got {type(checkpoint).__name__}")
    return checkpoint


def _state_dict_diagnostics(
    model_state: dict[str, torch.Tensor],
    checkpoint_state: dict[str, torch.Tensor],
) -> list[str]:
    model_keys = set(model_state)
    checkpoint_keys = set(checkpoint_state)

    missing = sorted(model_keys - checkpoint_keys)
    unexpected = sorted(checkpoint_keys - model_keys)
    shape_mismatches = sorted(
        (
            key,
            tuple(checkpoint_state[key].shape),
            tuple(model_state[key].shape),
        )
        for key in model_keys & checkpoint_keys
        if checkpoint_state[key].shape != model_state[key].shape
    )

    diagnostics = []
    if missing:
        diagnostics.append(f"missing keys: {missing[:10]}")
    if unexpected:
        diagnostics.append(f"unexpected keys: {unexpected[:10]}")
    if shape_mismatches:
        formatted = [
            f"{key} checkpoint{checkpoint_shape} != model{model_shape}"
            for key, checkpoint_shape, model_shape in shape_mismatches[:10]
        ]
        diagnostics.append(f"shape mismatches: {formatted}")
    return diagnostics


def _load_module_state(
    module: nn.Module,
    state_dict: dict[str, torch.Tensor],
    *,
    strict: bool,
    label: str,
) -> None:
    diagnostics = _state_dict_diagnostics(module.state_dict(), state_dict)
    if diagnostics:
        message = f"{label} state dict does not match module architecture: " + "; ".join(
            diagnostics
        )
        if strict:
            raise RuntimeError(message)
        logger.warning(message)

    module.load_state_dict(state_dict, strict=strict)


def _config_section(config: Any, section: str) -> dict[str, Any] | None:
    if not isinstance(config, dict):
        return None
    value = config.get(section)
    return value if isinstance(value, dict) else None


def _config_mismatches(
    saved_config: dict[str, Any],
    expected_config: dict[str, Any],
    section: str,
    keys: tuple[str, ...],
) -> list[str]:
    saved_section = _config_section(saved_config, section)
    expected_section = _config_section(expected_config, section)
    if saved_section is None or expected_section is None:
        return []

    mismatches = []
    for key in keys:
        if (
            key in saved_section
            and key in expected_section
            and saved_section[key] != expected_section[key]
        ):
            mismatches.append(
                f"{section}.{key}: checkpoint={saved_section[key]!r}, live={expected_section[key]!r}"
            )
    return mismatches


def _validate_checkpoint_config(saved_config: Any, expected_config: dict[str, Any] | None) -> None:
    if expected_config is None:
        return
    if not isinstance(saved_config, dict):
        raise ValueError("Checkpoint has no saved config; cannot validate resume compatibility")

    mismatches = []
    mismatches.extend(
        _config_mismatches(
            saved_config,
            expected_config,
            "model",
            (
                "name",
                "model_type",
                "architecture",
                "in_channels",
                "out_channels",
                "base_channels",
                "latent_channels",
                "latent_dim",
                "num_layers",
                "channel_mults",
                "num_res_blocks",
                "attention_resolutions",
                "image_size",
                "num_train_timesteps",
                "beta_schedule",
                "prediction_type",
                "variance_type",
            ),
        )
    )
    mismatches.extend(
        _config_mismatches(
            saved_config,
            expected_config,
            "scheduler",
            ("name", "schedule_type", "num_train_timesteps", "beta_start", "beta_end", "s"),
        )
    )
    if mismatches:
        raise ValueError("Checkpoint config does not match live config: " + "; ".join(mismatches))


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    scheduler: Any | None = None,
    step: int = 0,
    epoch: int = 0,
    best_metric: float | None = None,
    config: dict[str, Any] | None = None,
    ema_model: nn.Module | None = None,
    **extra_state,
) -> None:
    """Save checkpoint to disk.

    Args:
        path: Path to save checkpoint
        model: Model to save
        optimizer: Optimizer to save (optional)
        scheduler: Learning rate scheduler to save (optional)
        step: Current training step
        epoch: Current training epoch
        best_metric: Best validation metric (optional)
        config: Configuration dict (optional)
        ema_model: EMA model to save (optional)
        **extra_state: Additional state to save
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "step": step,
        "epoch": epoch,
    }

    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()

    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()

    if best_metric is not None:
        checkpoint["best_metric"] = best_metric

    if config is not None:
        checkpoint["config"] = config

    if ema_model is not None:
        checkpoint["ema_model_state_dict"] = ema_model.state_dict()

    # Add any extra state
    checkpoint.update(extra_state)

    # Save with atomic write
    tmp_path = path.with_suffix(".tmp")
    torch.save(checkpoint, tmp_path)
    tmp_path.replace(path)

    logger.info(f"Saved checkpoint to {path}")


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    scheduler: Any | None = None,
    ema_model: nn.Module | None = None,
    device: str = "cpu",
    strict: bool = True,
    expected_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load checkpoint from disk.

    Args:
        path: Path to checkpoint
        model: Model to load weights into
        optimizer: Optimizer to load state into (optional)
        scheduler: Scheduler to load state into (optional)
        ema_model: EMA model to load weights into (optional)
        device: Device to load checkpoint to
        strict: Whether to strictly enforce state dict keys match

    Returns:
        Dictionary with checkpoint metadata (step, epoch, etc.)
    """
    logger.info(f"Loading checkpoint from {path}")
    checkpoint = read_checkpoint(path, device=device)
    _validate_checkpoint_config(checkpoint.get("config"), expected_config)

    # Load model weights
    model_state = checkpoint.get("model_state_dict")
    if not isinstance(model_state, dict):
        raise ValueError("Checkpoint missing 'model_state_dict'")
    _load_module_state(model, model_state, strict=strict, label="model")

    # Load optimizer state
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    # Load scheduler state
    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    # Load EMA model weights
    if ema_model is not None and "ema_model_state_dict" in checkpoint:
        ema_state = checkpoint["ema_model_state_dict"]
        if not isinstance(ema_state, dict):
            raise ValueError("Checkpoint 'ema_model_state_dict' must be a state dict")
        _load_module_state(ema_model, ema_state, strict=strict, label="EMA model")

    # Return metadata
    metadata = {
        "step": checkpoint.get("step", 0),
        "epoch": checkpoint.get("epoch", 0),
        "best_metric": checkpoint.get("best_metric"),
        "config": checkpoint.get("config"),
    }

    logger.info(f"Loaded checkpoint from step {metadata['step']}, epoch {metadata['epoch']}")

    return metadata
