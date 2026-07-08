#!/usr/bin/env python
"""Training script for generative models."""

import logging
from pathlib import Path

try:
    import hydra
    from omegaconf import DictConfig, OmegaConf
except ImportError as e:
    raise ImportError(
        "Hydra and OmegaConf are required for training. "
        "Install with: pip install hydra-core omegaconf"
    ) from e

import torch

from genlab.registries import (
    CALLBACK_REGISTRY,
    DATASET_REGISTRY,
    LOSS_REGISTRY,
    MODEL_REGISTRY,
    TRAINER_REGISTRY,
)
from genlab.utils import get_git_info, save_config, set_seed, setup_logging

logger = logging.getLogger(__name__)


def _config_kwargs(cfg: DictConfig, *drop_keys: str) -> dict:
    kwargs = OmegaConf.to_container(cfg, resolve=True) or {}
    if not isinstance(kwargs, dict):
        raise TypeError(f"Expected mapping config, got {type(kwargs).__name__}")
    for key in drop_keys:
        kwargs.pop(key, None)
    return kwargs


def _auto_loss_name(cfg: DictConfig) -> str:
    model_type = cfg.model.get("model_type", cfg.model.name)
    if model_type == "ddpm":
        return "diffusion"
    if model_type in {"vae", "beta_vae", "conditional_vae"}:
        return "elbo"
    return "reconstruction"


def _loss_config(cfg: DictConfig) -> tuple[str, dict]:
    loss_cfg = cfg.get("loss", {})
    loss_name = loss_cfg.get("name", "auto")
    if loss_name == "auto":
        loss_name = _auto_loss_name(cfg)
        loss_kwargs = {}
        if loss_name == "elbo":
            for key in ("beta", "kl_annealing", "kl_anneal_steps", "free_bits"):
                if key in cfg.model:
                    loss_kwargs[key] = cfg.model[key]
        return loss_name, loss_kwargs

    return loss_name, _config_kwargs(loss_cfg, "name")


def _apply_scheduler_config(cfg: DictConfig, model_kwargs: dict) -> None:
    if "scheduler" not in cfg:
        return
    model_type = cfg.model.get("model_type", cfg.model.name)
    if model_type != "ddpm":
        return

    scheduler_cfg = cfg.scheduler
    schedule_type = scheduler_cfg.get("schedule_type", scheduler_cfg.get("name"))
    if schedule_type is not None:
        model_kwargs["beta_schedule"] = schedule_type
    if "num_train_timesteps" in scheduler_cfg:
        model_kwargs["num_train_timesteps"] = scheduler_cfg.num_train_timesteps
    if "beta_start" in scheduler_cfg:
        model_kwargs["beta_start"] = scheduler_cfg.beta_start
    if "beta_end" in scheduler_cfg:
        model_kwargs["beta_end"] = scheduler_cfg.beta_end
    if "s" in scheduler_cfg:
        model_kwargs["schedule_offset"] = scheduler_cfg.s
    if "clip_sample" in scheduler_cfg:
        model_kwargs["clip_sample"] = scheduler_cfg.clip_sample


def _trainer_kwargs(cfg: DictConfig) -> dict:
    trainer_kwargs = _config_kwargs(cfg.trainer, "name", "callbacks", "ema", "checkpoint", "sample")
    precision = cfg.runtime.get("precision", "fp32")
    if precision == "fp32":
        trainer_kwargs["mixed_precision"] = False
    elif precision in {"fp16-mixed", "bf16-mixed"}:
        trainer_kwargs["mixed_precision"] = True
    else:
        raise ValueError(
            "runtime.precision must be one of: fp32, fp16-mixed, bf16-mixed; "
            f"got {precision!r}"
        )
    trainer_kwargs["precision"] = precision
    return trainer_kwargs


def _callback_config(cfg: DictConfig, callback_name: str) -> dict:
    if callback_name == "ema" and "ema" in cfg.trainer:
        return dict(cfg.trainer.ema)
    if callback_name == "checkpoint" and "checkpoint" in cfg.trainer:
        callback_cfg = dict(cfg.trainer.checkpoint)
        if "checkpoint_every_n_steps" in cfg.trainer:
            callback_cfg.setdefault("save_every_n_steps", cfg.trainer.checkpoint_every_n_steps)
        return callback_cfg
    if callback_name == "checkpoint" and "checkpoint_every_n_steps" in cfg.trainer:
        return {"save_every_n_steps": cfg.trainer.checkpoint_every_n_steps}
    if callback_name == "sample" and "sample" in cfg.trainer:
        return dict(cfg.trainer.sample)
    return {}


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    """Main training function.

    Args:
        cfg: Hydra configuration

    Raises:
        ValueError: If required configuration sections are missing
    """
    if cfg.runtime.get("precision", "fp32") not in {"fp32", "fp16-mixed", "bf16-mixed"}:
        raise ValueError(
            "runtime.precision must be one of: fp32, fp16-mixed, bf16-mixed; "
            f"got {cfg.runtime.precision!r}"
        )

    if "scheduler" in cfg:
        model_type = cfg.model.get("model_type", cfg.model.name)
        if model_type == "ddpm":
            schedule_type = cfg.scheduler.get("schedule_type", cfg.scheduler.get("name"))
            if schedule_type is not None:
                cfg.model.beta_schedule = schedule_type
            if "num_train_timesteps" in cfg.scheduler:
                cfg.model.num_train_timesteps = cfg.scheduler.num_train_timesteps
            if "beta_start" in cfg.scheduler:
                cfg.model.beta_start = cfg.scheduler.beta_start
            if "beta_end" in cfg.scheduler:
                cfg.model.beta_end = cfg.scheduler.beta_end
            if "s" in cfg.scheduler:
                cfg.model.schedule_offset = cfg.scheduler.s
            if "clip_sample" in cfg.scheduler:
                cfg.model.clip_sample = cfg.scheduler.clip_sample

    precision = cfg.runtime.get("precision", "fp32")
    cfg.trainer.precision = precision
    cfg.trainer.mixed_precision = precision in {"fp16-mixed", "bf16-mixed"}

    # Validate configuration
    required_sections = ["project", "runtime", "dataset", "model", "optimizer", "trainer"]
    for section in required_sections:
        if section not in cfg:
            raise ValueError(
                f"Configuration missing required section: '{section}'. "
                f"Check your config.yaml and ensure all defaults are set."
            )

    # Validate required fields
    if "name" not in cfg.dataset:
        raise ValueError("Dataset config must have 'name' field")
    if "name" not in cfg.model:
        raise ValueError("Model config must have 'name' field")

    # Setup output directory
    output_dir = Path.cwd()
    setup_logging(output_dir)

    # Print config
    logger.info("Configuration:")
    logger.info(OmegaConf.to_yaml(cfg))

    # Set seed
    set_seed(cfg.project.seed, cfg.runtime.deterministic)

    logger.info(f"Output directory: {output_dir}")

    # Save configuration
    save_config(cfg, output_dir / "config.yaml")

    # Save git info
    git_info = get_git_info()
    logger.info(f"Git info: {git_info}")

    # Setup device
    device = cfg.runtime.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # Create dataset
    logger.info(f"Loading dataset: {cfg.dataset.name}")
    dataset_cls = DATASET_REGISTRY.get(cfg.dataset.name)
    dataset_kwargs = _config_kwargs(cfg.dataset, "name", "channels")
    dataset_module = dataset_cls(**dataset_kwargs)
    dataset_module.setup()

    train_dataloader = dataset_module.train_dataloader()
    val_dataloader = dataset_module.val_dataloader()

    logger.info(f"Train dataset size: {len(train_dataloader.dataset)}")
    logger.info(f"Val dataset size: {len(val_dataloader.dataset)}")

    # Create model
    logger.info(f"Creating model: {cfg.model.name}")
    model_cls = MODEL_REGISTRY.get(cfg.model.name)

    # Pass dataset info to model if needed
    model_kwargs = _config_kwargs(
        cfg.model,
        "name",
        "model_type",
        "learning_rate",
        "kl_annealing",
        "kl_anneal_steps",
        "free_bits",
        "class_conditioning",
    )
    _apply_scheduler_config(cfg, model_kwargs)

    # Add dataset-specific info
    if hasattr(dataset_module, "image_shape"):
        channels = dataset_module.image_shape[0]
        model_kwargs.setdefault("in_channels", channels)
        model_kwargs.setdefault("out_channels", channels)
        model_kwargs.setdefault("image_size", dataset_module.image_shape[-1])

    model = model_cls(**model_kwargs)

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {num_params:,}")

    # Create loss
    logger.info("Creating loss")
    loss_name, loss_kwargs = _loss_config(cfg)
    loss_cls = LOSS_REGISTRY.get(loss_name)
    loss_fn = loss_cls(**loss_kwargs)

    # Create optimizer
    optimizer_cls = getattr(torch.optim, cfg.optimizer._target_.split(".")[-1])
    optimizer_kwargs = _config_kwargs(cfg.optimizer, "_target_", "name")
    optimizer = optimizer_cls(model.parameters(), **optimizer_kwargs)

    # Create callbacks
    callbacks = []
    if "callbacks" in cfg.trainer and cfg.trainer.callbacks:
        for callback_name in cfg.trainer.callbacks:
            if callback_name in CALLBACK_REGISTRY:
                callback_cls = CALLBACK_REGISTRY.get(callback_name)

                callback_cfg = _callback_config(cfg, callback_name)
                callback = callback_cls(**callback_cfg)
                callbacks.append(callback)
                logger.info(f"Added callback: {callback_name}")

    # Create trainer
    logger.info("Creating trainer")
    trainer_kwargs = _trainer_kwargs(cfg)

    trainer = TRAINER_REGISTRY.get("base")(
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        device=device,
        output_dir=output_dir,
        metrics_path=output_dir / "metrics.jsonl",
        callbacks=callbacks,
        config=OmegaConf.to_container(cfg, resolve=True),
        **trainer_kwargs,
    )

    # Start training
    logger.info("Starting training...")
    trainer.train()

    logger.info("Training complete!")


if __name__ == "__main__":
    main()
