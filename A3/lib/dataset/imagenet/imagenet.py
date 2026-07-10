import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Tuple

import torchvision.transforms as transforms

from ..loader import MetaLoader

SCRIPT_PATH = str(Path(__file__).parent)
IMAGENET_CLASS_INDEX = os.path.join(SCRIPT_PATH, "imagenet_class_index.json")
ILSVRC2012_VAL_LABELS = os.path.join(SCRIPT_PATH, "ILSVRC2012_val_labels.json")


logger = logging.getLogger("__name__")


class ImageNet(MetaLoader):
    def __init__(
        self,
        path: str,
        train_max_img: int = -1,
        test_max_img: int = -1,
        batch_size: int = 1,
        mode: str = "base",
        **kwargs,
    ) -> None:
        super().__init__(
            path=path,
            train_max_img=train_max_img,
            test_max_img=test_max_img,
            batch_size=batch_size,
            mode=mode,
            **kwargs,
        )

        self._n_classes = 1000
        self._n_channels = 3
        self._pre_resize_size: Tuple[int, int] = (256, 256)
        self._input_size: Tuple[int, int] = (224, 224)
        self._mean = [0.485, 0.456, 0.406]
        self._std = [0.229, 0.224, 0.225]

        with open(IMAGENET_CLASS_INDEX, "rb") as f:
            classes = json.load(f)
            self._id_to_symbol = {k: v[0] for k, v in classes.items()}
            self._id_to_name = {k: v[1] for k, v in classes.items()}
        self._symbol_to_id = {v: k for k, v in self._id_to_symbol.items()}
        with open(ILSVRC2012_VAL_LABELS, "rb") as f:
            self._valfile_to_symbol = json.load(f)

    def paths(self, is_target: bool = False) -> Dict[str, str]:
        return {
            "train": os.path.join(self._path, "train"),
            "test": os.path.join(self._path, "val"),
            "viz": os.path.join(self._path, "val"),
        }

    def get_transform(self, train: bool = True) -> transforms.Compose:
        if train:
            return transforms.Compose(
                [
                    transforms.Resize(self._pre_resize_size),
                    transforms.CenterCrop(self._input_size),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                ]
            )
        return transforms.Compose(
            [
                transforms.Resize(self._pre_resize_size),
                transforms.CenterCrop(self._input_size),
                transforms.ToTensor(),
            ]
        )

    def train_filenames(self, is_target: bool = False) -> Dict[str, List[str]]:
        res = {}
        train_path = self.paths(is_target)["train"]
        for id, symbol in self._id_to_symbol.items():
            path = os.path.join(train_path, symbol)
            res[id] = [os.path.join(symbol, file) for file in os.listdir(path)]
        return res

    def test_filenames(self, is_target: bool = False) -> Dict[str, List[str]]:
        res = {id: [] for id in self._symbol_to_id.values()}
        all_files = set(os.listdir(self.paths(is_target)["test"]))
        for file, symbol in self._valfile_to_symbol.items():
            if file in all_files:
                res[self._symbol_to_id[symbol]].append(file)
        return res
