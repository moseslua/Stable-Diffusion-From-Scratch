#!/usr/bin/env python
"""Sampling script for generating images."""

import argparse
import logging
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

from genlab.registries import MODEL_REGISTRY
from genlab.utils import get_device
from genlab.utils.checkpoint import load_checkpoint, read_checkpoint
from genlab.visualization import save_image_grid

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _config_kwargs(cfg: DictConfig, *drop_keys: str) -> dict:
    kwargs = OmegaConf.to_container(cfg, resolve=True) or {}
    if not isinstance(kwargs, dict):
        raise TypeError(f"Expected mapping config, got {type(kwargs).__name__}")
    for key in drop_keys:
        kwargs.pop(key, None)
    return kwargs


def _load_experiment_config(checkpoint_path: Path, config_path: str | None) -> DictConfig:
    if config_path is not None:
        loaded_config = OmegaConf.load(config_path)
        if not isinstance(loaded_config, DictConfig):
            raise TypeError(f"Expected mapping config at {config_path}")
        return loaded_config

    checkpoint = read_checkpoint(checkpoint_path, device="cpu")
    config = checkpoint.get("config")
    if config is None:
        raise ValueError("Checkpoint has no saved config; pass --config to instantiate the model")
    loaded_config = OmegaConf.create(config)
    if not isinstance(loaded_config, DictConfig):
        raise TypeError("Checkpoint config must be a mapping")
    return loaded_config


def _build_model(cfg: DictConfig):
    model_cls = MODEL_REGISTRY.get(cfg.model.name)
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
    if "dataset" in cfg:
        channels = cfg.dataset.get("channels")
        image_size = cfg.dataset.get("image_size")
        if channels is not None:
            model_kwargs.setdefault("in_channels", channels)
            model_kwargs.setdefault("out_channels", channels)
        if image_size is not None:
            model_kwargs.setdefault("image_size", image_size)
    return model_cls(**model_kwargs)


def main():
    parser = argparse.ArgumentParser(description="Generate samples from trained model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    parser.add_argument(
        "--config", type=str, default=None, help="Path to config for old checkpoints"
    )
    parser.add_argument("--num_samples", type=int, default=64, help="Number of samples")
    parser.add_argument("--output", type=str, default="samples.png", help="Output path")
    parser.add_argument("--device", type=str, default="auto", help="Device")
    parser.add_argument("--sampler", type=str, default="ddpm", help="Sampler type")
    parser.add_argument("--num_steps", type=int, default=1000, help="Sampling steps")
    parser.add_argument("--nrow", type=int, default=8, help="Images per row")

    args = parser.parse_args()

    # Load checkpoint
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    logger.info(f"Loading checkpoint from {checkpoint_path}")

    cfg = _load_experiment_config(checkpoint_path, args.config)
    device = get_device(args.device)
    model = _build_model(cfg).to(device)
    load_checkpoint(checkpoint_path, model, device=str(device))

    logger.info(f"Generating {args.num_samples} samples...")
    with torch.no_grad():
        samples = model.sample(
            num_samples=args.num_samples,
            device=str(device),
            sampler_type=args.sampler,
            num_steps=args.num_steps,
        )

    if samples.ndim != 4:
        raise ValueError(f"Expected image samples [B, C, H, W], got shape {tuple(samples.shape)}")

    samples = samples.detach().cpu()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_image_grid(samples, output_path, nrow=args.nrow)

    logger.info(f"Saved samples to {output_path}")


if __name__ == "__main__":
    main()
