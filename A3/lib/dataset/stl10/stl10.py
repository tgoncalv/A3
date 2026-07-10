import logging
import os
from pathlib import Path

import torchvision.transforms as transforms
from torchvision import datasets

from A3.lib.dataset._torch_playground import TorchPlaygroundLoader

SCRIPT_PATH = str(Path(__file__).parent)
STL10_CLASSES_PATH = os.path.join(SCRIPT_PATH, "stl10_classes.json")

logger = logging.getLogger("__name__")


class Stl10(TorchPlaygroundLoader):
    _n_channels = 3
    _mean = [0.4914, 0.4822, 0.4465]
    _std = [0.2023, 0.1994, 0.2010]
    _n_classes = 10
    _input_size = (96, 96)
    _torch_dataset = datasets.STL10
    _train_map_path = os.path.join(SCRIPT_PATH, "stl10_train_mapping.json")
    _test_map_path = os.path.join(SCRIPT_PATH, "stl10_test_mapping.json")
    _classes_path = STL10_CLASSES_PATH

    def get_transform(self, train: bool = True) -> transforms.Compose:
        if train:
            return transforms.Compose(
                [
                    transforms.Pad(4),
                    transforms.RandomCrop(self._input_size),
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
