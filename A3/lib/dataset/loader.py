from __future__ import annotations

import abc
import logging
import os
from typing import Any, Callable, Dict, List, Optional, Tuple, cast

import torch
import torch.utils.data
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset
from torchvision.datasets.folder import pil_loader

from A3.core.types import DataLoader

from .utils import split_ids_filenames, get_samples

logger = logging.getLogger("__name__")


class ImageDataset(Dataset):
    def __init__(
        self,
        input_size: Tuple[int, int],
        path: str,
        filenames: Dict[str, List[str]],
        max_img: int = -1,
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        super().__init__()
        logger.info(f"Initializing {self.__class__.__name__} from path {path}")
        self._path = path
        self._max_img = max_img
        self._transforms: Callable[[Image.Image], torch.Tensor] = (
            transform
            if transform is not None
            else transforms.Compose(
                [
                    transforms.Resize(input_size),
                    transforms.ToTensor(),
                ]
            )
        )
        self._keys, self._filenames = split_ids_filenames(
            ids_filenames=filenames,
            max_img=self._max_img,
        )
        self._max_img = len(self._filenames)

    def __len__(self) -> int:
        return self._max_img

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        filename = self._filenames[idx]
        path = os.path.join(self._path, filename)
        img = self._transforms(pil_loader(path))
        label = self._keys[idx]
        return (img, label, filename)


class MetaLoader:
    def __init__(
        self,
        path: str,
        train_max_img: int = -1,
        test_max_img: int = -1,
        batch_size: int = 1,
        mode: str = "base",
    ) -> None:
        """Base class for loading Train/test dataloaders along with information
        about data, such at the input size, the number of classes, ...

        Args:
            path: Path to the dataset.
            max_img_set: Max set of images that the train dataloader can
                contain. Default is -1, in which case there is no limit.
        """
        logger.info(f"Initializing metaloader with path {path}")
        self._path = path
        self._train_max_img = train_max_img
        self._test_max_img = test_max_img

        self.batch_size = batch_size

        self._input_size: Tuple[int, int]
        self._n_classes: int
        self._n_channels: int
        self._mean: List[float]
        self._std: List[float]
        self._filenames_cache: Optional[Dict[str, Dict[str, List[str]]]] = None

        self._all_modes = ["base"]
        if mode not in self._all_modes:
            raise ValueError(
                f"Mode '{mode}' is not valid. The supported types are:"
                f" {self._all_modes}"
            )
        self._mode = mode

    @property
    def path(self) -> str:
        return self._path

    def paths(self) -> Dict[str, str]:
        return {
            "train": os.path.join(self._path, "train"),
            "test": os.path.join(self._path, "test"),
            "viz": os.path.join(self._path, "test"),
        }

    @property
    def input_size(self) -> Tuple[int, int]:
        return self._input_size

    @property
    def n_classes(self) -> int:
        return self._n_classes

    @property
    def n_channels(self) -> int:
        return self._n_channels

    @property
    def mean(self) -> List[float]:
        return self._mean

    @property
    def std(self) -> List[float]:
        return self._std

    @abc.abstractmethod
    def get_transform(self, train: bool = True) -> transforms.Compose:
        pass

    @abc.abstractmethod
    def train_filenames(self) -> Dict[str, List[str]]:
        """Return dict with the class id as key and the relative path to the
        files corresponding to this id as values."""
        pass

    @abc.abstractmethod
    def test_filenames(self) -> Dict[str, List[str]]:
        """Return dict with the class id as key and the relative path to the
        files corresponding to this id as values."""
        pass

    def filenames(self) -> Dict[str, Dict[str, List[str]]]:
        if self._filenames_cache is None:
            test_filenames = self.test_filenames()
            self._filenames_cache = {
                "train": self.train_filenames(),
                "test": test_filenames,
                "viz": test_filenames,
            }
        return self._filenames_cache

    def _dataset_kwargs(self, mode: str) -> Dict[str, Any]:
        if mode == "train":
            _max_img = self._train_max_img
            _transform = self.get_transform(train=True)
        elif mode == "test":
            _max_img = self._test_max_img
            _transform = self.get_transform(train=False)
        else:
            raise ValueError(
                f"Mode '{mode}' is not valid. The supported types are:"
                f" {self.paths()}"
            )
        res = {
            "input_size": self._input_size,
            "max_img": _max_img,
            "transform": _transform,
        }
        if self._mode == "base":
            return {
                **res,
                "path": self.paths()[mode],
                "filenames": self.filenames()[mode],
            }
        raise ValueError(f"Mode '{self._mode}' is not valid.")

    def _dataset(self, mode: str) -> Dataset:
        """Return the dataset."""
        if self._mode == "base":
            _dataset = ImageDataset
        else:
            raise ValueError(f"Mode '{self._mode}' is not valid.")
        return _dataset(**self._dataset_kwargs(mode))

    def dataloader(self, mode: str) -> DataLoader:
        """Returns a fully-functional data loader.

        Args:
            mode: Either "train" or "val".
        """
        if mode not in self.paths():
            raise ValueError(
                f"Mode '{mode}' is not valid. The supported types are:"
                f" {self.paths()}"
            )
        # shape: (batch_size, C, H, W)
        return torch.utils.data.DataLoader(
            self._dataset(mode),
            batch_size=self.batch_size,
            shuffle=mode == "train",
            pin_memory=True,
        )

    def get_viz_data(
        self,
        viz_dict: Dict[str, Dict[int, List[int]]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return a fixed set of images for visualization."""
        _transform: Callable[[Image.Image], torch.Tensor] = transforms.Compose(
            [
                transforms.Resize(self._input_size),
                transforms.ToTensor(),
            ]
        )
        name = self.__class__.__name__.lower()
        keys, vals = get_samples(
            filenames=self.filenames()["viz"],
            desired_classes={str(k): v for k, v in viz_dict[name].items()},
        )
        imgs = torch.stack(
            [
                cast(
                    torch.Tensor,
                    _transform(
                        pil_loader(
                            os.path.join(self.paths()["viz"], p),
                        ),
                    ),
                )
                for p in vals
            ]
        )
        return imgs, torch.tensor(keys, device=imgs.device)
