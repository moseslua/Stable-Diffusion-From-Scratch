"""CIFAR-10 dataset module."""

import torch
from torch import Tensor
from torchvision import datasets, transforms

from genlab.data.base import BaseDatasetModule
from genlab.registries import DATASET_REGISTRY


@DATASET_REGISTRY.register("cifar10")
class CIFAR10Dataset(BaseDatasetModule):
    """CIFAR-10 dataset module."""

    def __init__(
        self,
        root: str = "data",
        image_size: int = 32,
        batch_size: int = 128,
        num_workers: int = 4,
        pin_memory: bool = True,
        drop_last: bool = True,
        normalize_mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
        normalize_std: tuple[float, float, float] = (0.5, 0.5, 0.5),
        augmentation: bool = True,
        random_flip: bool = True,
        random_crop: bool = False,
    ):
        super().__init__(root, batch_size, num_workers, pin_memory, drop_last)
        self.image_size = image_size
        self.normalize_mean = normalize_mean
        self.normalize_std = normalize_std
        self.augmentation = augmentation
        self.random_flip = random_flip
        self.random_crop = random_crop

    @property
    def name(self) -> str:
        return "cifar10"

    @property
    def image_shape(self) -> tuple[int, int, int]:
        return (3, self.image_size, self.image_size)

    @property
    def num_classes(self) -> int:
        return 10

    def setup(self, stage: str | None = None) -> None:
        """Setup CIFAR-10 dataset."""
        if stage in (None, "fit"):
            self.train_dataset = datasets.CIFAR10(
                root=self.root,
                train=True,
                transform=self.get_transforms(train=True),
                download=True,
            )

        if stage in (None, "validate", "test"):
            self.val_dataset = datasets.CIFAR10(
                root=self.root,
                train=False,
                transform=self.get_transforms(train=False),
                download=True,
            )
            self.test_dataset = self.val_dataset

    def get_transforms(self, train: bool = True) -> transforms.Compose:
        """Get CIFAR-10 transforms."""
        transform_list = []

        if train and self.augmentation:
            if self.random_crop:
                transform_list.append(transforms.RandomCrop(32, padding=4))
            if self.random_flip:
                transform_list.append(transforms.RandomHorizontalFlip())

        # Resize if needed
        if self.image_size != 32:
            transform_list.append(transforms.Resize(self.image_size))

        transform_list.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize(self.normalize_mean, self.normalize_std),
            ]
        )

        return transforms.Compose(transform_list)

    def denormalize(self, x: Tensor) -> Tensor:
        """Denormalize CIFAR-10 tensor."""
        mean = torch.tensor(self.normalize_mean).view(1, -1, 1, 1).to(x.device)
        std = torch.tensor(self.normalize_std).view(1, -1, 1, 1).to(x.device)
        x = x * std + mean
        return torch.clamp(x, 0, 1)
