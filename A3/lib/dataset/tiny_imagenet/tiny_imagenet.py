import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Tuple

import torchvision.transforms as transforms

from ..loader import MetaLoader

SCRIPT_PATH = str(Path(__file__).parent)
# source: https://github.com/aqua1907/tiny_imagenet/blob/master/t_imgNet_class_index.json  # noqa: E501
TINYIMAGENET_CLASS_INDEX = os.path.join(
    SCRIPT_PATH, "t_imgNet_class_index.json"
)
# created using info from `val/val_annotations.txt`
TINYIMAGENET_VAL_LABELS = os.path.join(SCRIPT_PATH, "tiny_val_labels.json")


logger = logging.getLogger("__name__")


class TinyImageNet(MetaLoader):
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

        self._n_classes = 200
        self._n_channels = 3
        self._input_size: Tuple[int, int] = (64, 64)
        self._mean = [0.485, 0.456, 0.406]
        self._std = [0.229, 0.224, 0.225]

        with open(TINYIMAGENET_CLASS_INDEX, "rb") as f:
            classes = json.load(f)
            self._id_to_symbol = {k: v[0] for k, v in classes.items()}
            self._id_to_name = {k: v[1][0] for k, v in classes.items()}
        self._symbol_to_id = {v: k for k, v in self._id_to_symbol.items()}
        with open(TINYIMAGENET_VAL_LABELS, "rb") as f:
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
                    transforms.RandomCrop(self._input_size, padding=4),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                ]
            )
        return transforms.Compose(
            [
                transforms.ToTensor(),
            ]
        )

    def train_filenames(self, is_target: bool = False) -> Dict[str, List[str]]:
        res = {}
        train_path = self.paths(is_target)["train"]
        for id, symbol in self._id_to_symbol.items():
            path = os.path.join(train_path, symbol, "images")
            res[id] = [
                os.path.join(symbol, "images", file)
                for file in os.listdir(path)
            ]
        return res

    def test_filenames(self, is_target: bool = False) -> Dict[str, List[str]]:
        res = {id: [] for id in self._symbol_to_id.values()}
        all_files = set(
            os.listdir(os.path.join(self.paths(is_target)["test"], "images"))
        )
        for file, symbol in self._valfile_to_symbol.items():
            if file in all_files:
                res[self._symbol_to_id[symbol]].append(
                    os.path.join("images", file)
                )
        return res
