import logging
import os
from pathlib import Path

import torchvision.transforms as transforms
from torchvision import datasets

from A3.lib.dataset._torch_playground import TorchPlaygroundLoader

SCRIPT_PATH = str(Path(__file__).parent)
SVHN_CLASSES_PATH = os.path.join(SCRIPT_PATH, "svhn_classes.json")

logger = logging.getLogger("__name__")


class Svhn(TorchPlaygroundLoader):
    _n_channels = 3
    _mean = [0.4914, 0.4822, 0.4465]
    _std = [0.2023, 0.1994, 0.2010]
    _n_classes = 10
    _input_size = (32, 32)
    _torch_dataset = datasets.SVHN
    _train_map_path = os.path.join(SCRIPT_PATH, "svhn_train_map.json")
    _test_map_path = os.path.join(SCRIPT_PATH, "svhn_test_map.json")
    # _train_map_path = os.path.join(SCRIPT_PATH, "svhn_train_map_slided.json")
    # _test_map_path = os.path.join(SCRIPT_PATH, "svhn_test_map_slided.json")
    _classes_path = SVHN_CLASSES_PATH

    def get_transform(self, train: bool = True) -> transforms.Compose:
        return transforms.Compose(
            [
                transforms.Resize(self._input_size),
                transforms.ToTensor(),
            ]
        )
