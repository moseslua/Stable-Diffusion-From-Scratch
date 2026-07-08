"""Generative Models from First Principles - A Research-Grade Framework."""

from importlib import import_module

from genlab.registries import (
    CALLBACK_REGISTRY,
    DATASET_REGISTRY,
    GENERATIVE_SCHEDULER_REGISTRY,
    LOSS_REGISTRY,
    METRIC_REGISTRY,
    MODEL_REGISTRY,
    OPTIMIZER_REGISTRY,
    SAMPLER_REGISTRY,
    SCHEDULER_REGISTRY,
    TRAINER_REGISTRY,
)

__version__ = "0.1.0"
__author__ = "Research Team"

for _module_name in (
    "genlab.data.mnist",
    "genlab.data.cifar10",
    "genlab.data.toy2d",
    "genlab.models.autoencoder",
    "genlab.models.vae",
    "genlab.models.unet",
    "genlab.models.ddpm",
    "genlab.losses.reconstruction",
    "genlab.losses.vae_loss",
    "genlab.losses.diffusion_loss",
    "genlab.metrics",
    "genlab.reporting",
    "genlab.schedulers.noise_scheduler",
    "genlab.samplers.ddpm_sampler",
    "genlab.trainers.base_trainer",
    "genlab.callbacks.checkpoint",
    "genlab.callbacks.ema",
    "genlab.callbacks.sample",
):
    import_module(_module_name)

del _module_name

__all__ = [
    "DATASET_REGISTRY",
    "MODEL_REGISTRY",
    "LOSS_REGISTRY",
    "OPTIMIZER_REGISTRY",
    "SCHEDULER_REGISTRY",
    "SAMPLER_REGISTRY",
    "TRAINER_REGISTRY",
    "METRIC_REGISTRY",
    "CALLBACK_REGISTRY",
    "GENERATIVE_SCHEDULER_REGISTRY",
]
