"""Type definitions for the generative modeling framework."""

from typing import Any, Literal, Protocol, TypeVar

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader

BatchDict = dict[str, Tensor]
LossDict = dict[str, Tensor]
MetricDict = dict[str, float]
ConfigDict = dict[str, Any]
Shape = tuple[int, ...]

# Generic types
T = TypeVar("T")
ModelType = TypeVar("ModelType", bound=nn.Module)


class DatasetModule(Protocol):
    """Protocol for dataset modules."""

    name: str
    image_shape: tuple[int, int, int]
    num_classes: int | None

    def setup(self, stage: str | None = None) -> None:
        """Setup dataset (download, load, etc)."""
        ...

    def train_dataloader(self) -> DataLoader:
        """Return training dataloader."""
        ...

    def val_dataloader(self) -> DataLoader:
        """Return validation dataloader."""
        ...

    def test_dataloader(self) -> DataLoader:
        """Return test dataloader."""
        ...

    def denormalize(self, x: Tensor) -> Tensor:
        """Denormalize tensor for visualization."""
        ...


class GenerativeModel(Protocol):
    """Protocol for generative models."""

    model_type: str

    def forward(self, batch: BatchDict, **kwargs) -> BatchDict:
        """Forward pass."""
        ...

    def sample(self, num_samples: int, **kwargs) -> Tensor:
        """Generate samples."""
        ...


class Loss(Protocol):
    """Protocol for loss functions."""

    def __call__(self, model_output: BatchDict, batch: BatchDict, step: int) -> LossDict:
        """Compute loss."""
        ...


class Sampler(Protocol):
    """Protocol for samplers."""

    def sample(
        self,
        model: nn.Module,
        shape: Shape,
        conditioning: BatchDict | None = None,
        num_steps: int = 50,
        seed: int | None = None,
    ) -> Tensor:
        """Generate samples."""
        ...


class Metric(Protocol):
    """Protocol for metrics."""

    higher_is_better: bool

    def update(self, preds: Tensor, targets: Tensor | None = None) -> None:
        """Update metric state."""
        ...

    def compute(self) -> MetricDict:
        """Compute final metric value."""
        ...

    def reset(self) -> None:
        """Reset metric state."""
        ...


class Callback(Protocol):
    """Protocol for training callbacks."""

    def on_train_start(self, trainer: Any) -> None:
        """Called at training start."""
        ...

    def on_train_end(self, trainer: Any) -> None:
        """Called at training end."""
        ...

    def on_epoch_start(self, trainer: Any, epoch: int) -> None:
        """Called at epoch start."""
        ...

    def on_epoch_end(self, trainer: Any, epoch: int) -> None:
        """Called at epoch end."""
        ...

    def on_batch_start(self, trainer: Any, batch: BatchDict, step: int) -> None:
        """Called at batch start."""
        ...

    def on_batch_end(self, trainer: Any, batch: BatchDict, step: int) -> None:
        """Called at batch end."""
        ...


# Prediction types for diffusion models
PredictionType = Literal["epsilon", "x0", "v"]

DeviceType = str | torch.device
