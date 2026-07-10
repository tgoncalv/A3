import json
from typing import Dict, Type

from A3.core.types import ArgsDict

from .imagenet import IMAGENET_CLASS_INDEX, ImageNet
from .tiny_imagenet import TinyImageNet, TINYIMAGENET_CLASS_INDEX
from .loader import MetaLoader
from .cifar import (
    CIFAR10_CLASSES_PATH,
    CIFAR100_CLASSES_PATH,
    Cifar10,
    Cifar100,
)
from .stl10 import STL10_CLASSES_PATH, Stl10
from .svhn import SVHN_CLASSES_PATH, Svhn

SUPPORTED_DATASET: Dict[str, Type[MetaLoader]] = {
    "imagenet": ImageNet,
    "tiny_imagenet": TinyImageNet,
    "cifar10": Cifar10,
    "cifar100": Cifar100,
    "stl10": Stl10,
    "svhn": Svhn,
}


def load_dataset_classes(dataset: str) -> Dict[int, str]:
    dataset = dataset.lower()
    if dataset == "imagenet":
        with open(IMAGENET_CLASS_INDEX, "rb") as f:
            classes = json.load(f)
        return {int(k): v[1] for k, v in classes.items()}
    if dataset == "tiny_imagenet":
        with open(TINYIMAGENET_CLASS_INDEX, "rb") as f:
            classes = json.load(f)
        return {int(k): v["name"] for k, v in classes.items()}
    if dataset == "cifar10":
        with open(CIFAR10_CLASSES_PATH) as f:
            classes = json.load(f)
        return {int(v): k for k, v in classes.items()}
    if dataset == "cifar100":
        with open(CIFAR100_CLASSES_PATH) as f:
            classes = json.load(f)
        return {int(v): k for k, v in classes.items()}
    if dataset == "stl10":
        with open(STL10_CLASSES_PATH) as f:
            classes = json.load(f)
        return {int(v): k for k, v in classes.items()}
    if dataset == "svhn":
        with open(SVHN_CLASSES_PATH) as f:
            classes = json.load(f)
        return {int(v): str((int(k) + 1) % 10) for k, v in classes.items()}
    raise ValueError(f"Unknown dataset: {dataset}")


def load_metaloader(args: ArgsDict, mode: str = "base") -> MetaLoader:
    """Load the loader containing the DataLoader and the data descriptions."""
    dataset = args.dataset.lower()
    if dataset not in SUPPORTED_DATASET:
        raise ValueError(
            f"'{dataset}' is not a valid dataset name. The Currently"
            f" supported datasets are: {SUPPORTED_DATASET}"
        )
    return SUPPORTED_DATASET[dataset](
        path=args.input,
        train_max_img=args.train_max_img,
        test_max_img=args.test_max_img,
        batch_size=args.batch_size,
        mode=mode,
    )
