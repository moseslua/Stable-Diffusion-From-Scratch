"""Dataset modules."""

from genlab.data.base import BaseDatasetModule
from genlab.data.cifar10 import CIFAR10Dataset
from genlab.data.mnist import MNISTDataset
from genlab.data.toy2d import Toy2DDataset

__all__ = [
    "BaseDatasetModule",
    "MNISTDataset",
    "CIFAR10Dataset",
    "Toy2DDataset",
]
