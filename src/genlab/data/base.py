"""Base dataset module."""

from abc import ABC, abstractmethod
from pathlib import Path

from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class BaseDatasetModule(ABC):
    """Base class for dataset modules."""

    def __init__(
        self,
        root: str = "data",
        batch_size: int = 128,
        num_workers: int = 4,
        pin_memory: bool = True,
        drop_last: bool = True,
    ):
        self.root = Path(root)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.drop_last = drop_last

        self.train_dataset: Dataset | None = None
        self.val_dataset: Dataset | None = None
        self.test_dataset: Dataset | None = None

    @property
    @abstractmethod
    def name(self) -> str:
        """Dataset name."""
        ...

    @property
    @abstractmethod
    def image_shape(self) -> tuple[int, int, int]:
        """Image shape (C, H, W)."""
        ...

    @property
    def num_classes(self) -> int | None:
        """Number of classes (None for unsupervised)."""
        return None

    @abstractmethod
    def setup(self, stage: str | None = None) -> None:
        """Setup dataset (download, load, etc).

        Args:
            stage: Stage name ('fit', 'validate', 'test', None for all)
        """
        ...

    @abstractmethod
    def get_transforms(self, train: bool = True) -> transforms.Compose:
        """Get data transforms.

        Args:
            train: Whether transforms are for training

        Returns:
            Composed transforms
        """
        ...

    def train_dataloader(self) -> DataLoader:
        """Return training dataloader."""
        if self.train_dataset is None:
            self.setup("fit")
        if self.train_dataset is None:
            raise RuntimeError("Training dataset was not initialized")

        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=self.drop_last,
        )

    def val_dataloader(self) -> DataLoader:
        """Return validation dataloader."""
        if self.val_dataset is None:
            self.setup("validate")
        if self.val_dataset is None:
            raise RuntimeError("Validation dataset was not initialized")

        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=False,
        )

    def test_dataloader(self) -> DataLoader:
        """Return test dataloader."""
        if self.test_dataset is None:
            self.setup("test")
        if self.test_dataset is None:
            raise RuntimeError("Test dataset was not initialized")

        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=False,
        )

    @abstractmethod
    def denormalize(self, x: Tensor) -> Tensor:
        """Denormalize tensor for visualization.

        Args:
            x: Normalized tensor

        Returns:
            Denormalized tensor in [0, 1]
        """
        ...
