"""
Class for datasets implemented by Torch Playground:
https://github.com/aaron-xichen/pytorch-playground
"""

import abc
import json
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Type, Union

import torch
import torch.utils.data
from PIL import Image
from torchvision import datasets, transforms

from A3.lib.dataset.loader import ImageDataset, MetaLoader

from .utils import get_samples

_TorchCifarDataset = Union[Type[datasets.CIFAR10], Type[datasets.CIFAR100]]

_TorchDatasets = Union[
    _TorchCifarDataset,
    Type[datasets.STL10],
    Type[datasets.SVHN],
]


def get_torch_dataset(
    path: str,
    train: bool,
    max_img: int,
    dataset: _TorchDatasets,
    filename_to_idx: Dict[str, int],
    transforms: Callable[[Image.Image], torch.Tensor],
):
    _dataset_kwargs = {
        "root": path,
        "transform": transforms,
        "download": False,
    }
    if issubclass(dataset, datasets.CIFAR10):
        _dataset_kwargs["train"] = train
    else:
        _dataset_kwargs["split"] = "train" if train else "test"
    torch_dataset = dataset(**_dataset_kwargs)
    if max_img == len(filename_to_idx) and len(torch_dataset) != max_img:
        raise ValueError(
            "The number of images in torchvision's"
            f" {torch_dataset.__class__.__name__} dataset does not"
            " match the number of images in the mapping"
            f" file.({len(torch_dataset)} !="
            f" {len(filename_to_idx)})"
        )
    return torch_dataset


class _TorchPlaygroundDataset(ImageDataset):
    def __init__(
        self,
        # global parameters
        input_size: Tuple[int, int],
        path: str,
        filenames: Dict[str, List[str]],
        # specific to this class
        dataset: _TorchDatasets,
        filename_idx_map: Dict[str, int],
        train: bool,
        # optional (global) parameters
        max_img: int = -1,
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        super().__init__(
            input_size=input_size,
            path=path,
            filenames=filenames,
            max_img=max_img,
            transform=transform,
        )
        self._dataset = dataset
        self._filename_to_idx = filename_idx_map
        self._train = train
        self._torch_dataset = self.get_torch_dataset()

    def get_torch_dataset(self):
        return get_torch_dataset(
            path=self._path,
            train=self._train,
            max_img=self._max_img,
            dataset=self._dataset,
            filename_to_idx=self._filename_to_idx,
            transforms=self._transforms,
        )

    def __getitem__(
        self,
        idx: int,
    ) -> Tuple[torch.Tensor, int, str]:
        filename = self._filenames[idx]
        img, label = self._torch_dataset[self._filename_to_idx[filename]]
        if label != self._keys[idx]:
            raise ValueError(
                f"The label of the image {filename} reported by"
                f" {self.__class__.__name__} ({self._keys[idx]})"
                " is different from the label reported by torchvision's"
                f" {self._torch_dataset.__class__.__name__} dataset ({label})."
            )
        return (img, label, filename)


class TorchPlaygroundLoader(MetaLoader):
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
        # to be defined by the child class
        self._n_channels: int
        self._mean: List[float]
        self._std: List[float]
        self._n_classes: int
        self._input_size: Tuple[int, int]
        self._torch_dataset: _TorchDatasets
        self._train_map_path: str
        self._test_map_path: str
        self._classes_path: str

        with open(self._train_map_path) as f:
            self._train_filename_cls = json.load(f)
        with open(self._test_map_path) as f:
            self._test_filename_cls = json.load(f)
        with open(self._classes_path) as f:
            self._classname_to_idx = json.load(f)
        self._train_filenames_cache: Optional[Dict[str, List[str]]] = None
        self._test_filenames_cache: Optional[Dict[str, List[str]]] = None
        self._train_filename_idx_map_cache: Optional[Dict[str, int]] = None
        self._test_filename_idx_map_cache: Optional[Dict[str, int]] = None

    def paths(self) -> Dict[str, str]:
        return {
            "train": self._path,
            "test": self._path,
            "viz": self._path,
        }

    def _filenames_by_class(
        self,
        filename_cls: Dict[str, Sequence[str]],
    ) -> Dict[str, List[str]]:
        res = {}
        for id, (filename, classname) in filename_cls.items():
            class_id = str(self._classname_to_idx[classname])
            res.setdefault(class_id, []).append(f"{filename}_{id}")
        return res

    def train_filenames(self) -> Dict[str, List[str]]:
        if self._train_filenames_cache is None:
            self._train_filenames_cache = self._filenames_by_class(
                self._train_filename_cls
            )
        return self._train_filenames_cache

    def test_filenames(self) -> Dict[str, List[str]]:
        if self._test_filenames_cache is None:
            self._test_filenames_cache = self._filenames_by_class(
                self._test_filename_cls
            )
        return self._test_filenames_cache

    def _filename_idx_map(
        self,
        filename_cls: Dict[str, Sequence[str]],
    ) -> Dict[str, int]:
        return {
            f"{filename}_{id}": int(id)
            for id, (filename, _) in filename_cls.items()
        }

    @property
    def train_filename_idx_map(self) -> Dict[str, int]:
        if self._train_filename_idx_map_cache is None:
            self._train_filename_idx_map_cache = self._filename_idx_map(
                self._train_filename_cls
            )
        return self._train_filename_idx_map_cache

    @property
    def test_filename_idx_map(self) -> Dict[str, int]:
        if self._test_filename_idx_map_cache is None:
            self._test_filename_idx_map_cache = self._filename_idx_map(
                self._test_filename_cls
            )
        return self._test_filename_idx_map_cache

    @abc.abstractmethod
    def get_transform(self, train: bool = True) -> transforms.Compose:
        pass

    def _dataset(self, mode: str) -> _TorchPlaygroundDataset:
        """Return the dataset."""
        if self._mode == "base":
            _dataset = _TorchPlaygroundDataset
        else:
            raise ValueError(f"Mode '{self._mode}' is not valid.")

        if mode == "train":
            filename_idx_map = self.train_filename_idx_map
            train = True
        elif mode == "test":
            filename_idx_map = self.test_filename_idx_map
            train = False
        else:
            raise ValueError(f"Mode '{mode}' is not valid.")

        return _dataset(
            **self._dataset_kwargs(mode),
            dataset=self._torch_dataset,
            filename_idx_map=filename_idx_map,
            train=train,
        )

    def get_viz_data(
        self,
        viz_dict: Dict[str, Dict[int, List[int]]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return a fixed set of images for visualization."""
        name = self.__class__.__name__.lower()
        keys, vals = get_samples(
            filenames=self.filenames()["viz"],
            desired_classes={str(k): v for k, v in viz_dict[name].items()},
        )

        _torch_dataset = get_torch_dataset(
            path=self._path,
            train=False,
            max_img=-1,
            dataset=self._torch_dataset,
            filename_to_idx=self.test_filename_idx_map,
            transforms=transforms.Compose(
                [
                    transforms.Resize(self._input_size),
                    transforms.ToTensor(),
                ],
            ),
        )

        imgs = []
        for key, val in zip(keys, vals):
            img, label = _torch_dataset[self.test_filename_idx_map[val]]
            if label != key:
                raise ValueError(
                    "The labels of the source images reported by"
                    f" {self.__class__.__name__} ({key})"
                    " is different from the label reported by torchvision's"
                    f" {_torch_dataset.__class__.__name__} dataset ({label})."
                )
            imgs.append(img)
        return torch.stack(imgs), torch.tensor(keys, device=imgs[0].device)
