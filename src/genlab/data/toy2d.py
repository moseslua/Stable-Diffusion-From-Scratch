"""Toy 2D datasets for visualization."""

import numpy as np
import torch
from sklearn.datasets import make_moons, make_swiss_roll
from torch import Tensor
from torch.utils.data import TensorDataset

from genlab.data.base import BaseDatasetModule
from genlab.registries import DATASET_REGISTRY


def make_gaussian_mixture(n_samples: int = 10000, n_components: int = 8, std: float = 0.1):
    """Create 2D Gaussian mixture dataset."""
    theta = np.linspace(0, 2 * np.pi, n_components, endpoint=False)
    centers = np.stack([np.cos(theta), np.sin(theta)], axis=1)

    samples_per_component = n_samples // n_components
    data = []

    for center in centers:
        samples = np.random.randn(samples_per_component, 2) * std + center
        data.append(samples)

    return np.concatenate(data, axis=0).astype(np.float32)


def make_checkerboard(n_samples: int = 10000, n_per_side: int = 4):
    """Create 2D checkerboard dataset."""
    chunks = []
    for i in range(n_per_side):
        for j in range(n_per_side):
            if (i + j) % 2 == 0:
                # Sample from this square
                x = np.random.rand(n_samples // (n_per_side**2 // 2), 2)
                x[:, 0] = x[:, 0] + i
                x[:, 1] = x[:, 1] + j
                chunks.append(x)

    data = np.concatenate(chunks, axis=0).astype(np.float32)
    # Center and scale
    data = (data - data.mean(axis=0)) / data.std(axis=0)
    return data


@DATASET_REGISTRY.register("toy2d")
class Toy2DDataset(BaseDatasetModule):
    """Toy 2D dataset for visualization."""

    def __init__(
        self,
        root: str = "data",
        dataset_type: str = "gaussian_mixture",
        n_samples: int = 10000,
        batch_size: int = 512,
        num_workers: int = 0,
        pin_memory: bool = True,
        drop_last: bool = True,
    ):
        super().__init__(root, batch_size, num_workers, pin_memory, drop_last)
        self.dataset_type = dataset_type
        self.n_samples = n_samples

    @property
    def name(self) -> str:
        return f"toy2d_{self.dataset_type}"

    @property
    def image_shape(self) -> tuple[int, int, int]:
        # Not applicable for 2D data
        return (1, 1, 2)

    def setup(self, stage: str | None = None) -> None:
        """Setup toy 2D dataset."""
        # Generate data
        if self.dataset_type == "gaussian_mixture":
            data = make_gaussian_mixture(self.n_samples)
        elif self.dataset_type == "moons":
            data, _ = make_moons(n_samples=self.n_samples, noise=0.05)
            data = data.astype(np.float32)
        elif self.dataset_type == "swiss_roll":
            data, _ = make_swiss_roll(n_samples=self.n_samples, noise=0.1)
            # Use only 2D projection
            data = data[:, [0, 2]].astype(np.float32)
            data = (data - data.mean(axis=0)) / data.std(axis=0)
        elif self.dataset_type == "checkerboard":
            data = make_checkerboard(self.n_samples)
        else:
            raise ValueError(f"Unknown dataset type: {self.dataset_type}")

        # Create tensor dataset
        data_tensor = torch.from_numpy(data)
        dataset = TensorDataset(data_tensor)

        # Split into train/val/test
        n_train = int(0.8 * len(dataset))
        n_val = int(0.1 * len(dataset))
        n_test = len(dataset) - n_train - n_val

        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            dataset, [n_train, n_val, n_test]
        )

        if stage in (None, "fit"):
            self.train_dataset = train_dataset

        if stage in (None, "validate"):
            self.val_dataset = val_dataset

        if stage in (None, "test"):
            self.test_dataset = test_dataset

    def get_transforms(self, train: bool = True):
        """No transforms for 2D data."""
        return None

    def denormalize(self, x: Tensor) -> Tensor:
        """No normalization for 2D data."""
        return x
