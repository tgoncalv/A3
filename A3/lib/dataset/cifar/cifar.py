import logging
import os
from pathlib import Path

import torchvision.transforms as transforms
from torchvision import datasets

from A3.lib.dataset._torch_playground import TorchPlaygroundLoader

SCRIPT_PATH = str(Path(__file__).parent)
CIFAR10_CLASSES_PATH = os.path.join(SCRIPT_PATH, "cifar10_classes.json")
CIFAR100_CLASSES_PATH = os.path.join(SCRIPT_PATH, "cifar100_classes.json")

logger = logging.getLogger("__name__")


class _Cifar(TorchPlaygroundLoader):
    _n_channels = 3
    _mean = [0.4914, 0.4822, 0.4465]
    _std = [0.2023, 0.1994, 0.2010]
    _input_size = (32, 32)

    def get_transform(self, train: bool = True) -> transforms.Compose:
        if train:
            return transforms.Compose(
                [
                    transforms.RandomCrop(self._input_size, padding=4),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                ]
            )
        return transforms.Compose(
            [
                transforms.Resize(self._input_size),
                transforms.ToTensor(),
            ]
        )


class Cifar10(_Cifar):
    _n_classes = 10
    _torch_dataset = datasets.CIFAR10
    _train_map_path = os.path.join(SCRIPT_PATH, "cifar10_train_mapping.json")
    _test_map_path = os.path.join(SCRIPT_PATH, "cifar10_test_mapping.json")
    _classes_path = CIFAR10_CLASSES_PATH


class Cifar100(_Cifar):
    _n_classes = 100
    _torch_dataset = datasets.CIFAR100
    _train_map_path = os.path.join(SCRIPT_PATH, "cifar100_train_mapping.json")
    _test_map_path = os.path.join(SCRIPT_PATH, "cifar100_test_mapping.json")
    _classes_path = CIFAR100_CLASSES_PATH
