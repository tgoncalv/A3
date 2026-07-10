from __future__ import annotations

import logging
from functools import partial
from typing import Any, Callable, Dict, Tuple

import torchvision.models as models

from A3.lib.model.classifier.base import BaseClassifier

from .resnet import resnet18, resnet50
from .wideresnet import wide_resnet34_10

logger = logging.getLogger("__name__")


# Using torch's default weights
# Source: https://pytorch.org/vision/stable/models.html
CLASSIFIERS_TORCH_IMAGENET: Dict[
    str, Tuple[Callable[..., BaseClassifier], Dict[str, Any]]
] = {
    "resnet18": (
        resnet18,
        {"default_weights": models.ResNet18_Weights.IMAGENET1K_V1},
    ),
    "resnet50": (
        resnet50,
        {"default_weights": models.ResNet50_Weights.IMAGENET1K_V2},
    ),
    "wideresnet-34-10": (
        wide_resnet34_10,
        {"default_weights": None},
    ),
}


CLASSIFIERS_TORCH_SMALL_10: Dict[
    str, Tuple[Callable[..., BaseClassifier], Dict[str, Any]]
] = {
    "resnet18": (
        partial(resnet18, num_classes=10),
        {"default_weights": None},
    ),
    "resnet50": (
        partial(resnet50, num_classes=10),
        {"default_weights": None},
    ),
    "wideresnet-34-10": (
        partial(wide_resnet34_10, num_classes=10),
        {"default_weights": None},
    ),
}


CLASSIFIERS_TORCH_SMALL_100: Dict[
    str, Tuple[Callable[..., BaseClassifier], Dict[str, Any]]
] = {
    "resnet18": (
        partial(resnet18, num_classes=100),
        {"default_weights": None},
    ),
    "resnet50": (
        partial(resnet50, num_classes=100),
        {"default_weights": None},
    ),
    "wideresnet-34-10": (
        partial(wide_resnet34_10, num_classes=100),
        {"default_weights": None},
    ),
}


CLASSIFIERS_TORCH_SMALL_200: Dict[
    str, Tuple[Callable[..., BaseClassifier], Dict[str, Any]]
] = {
    "resnet18": (
        partial(resnet18, num_classes=200),
        {"default_weights": None},
    ),
    "resnet50": (
        partial(resnet50, num_classes=200),
        {"default_weights": None},
    ),
    "wideresnet-34-10": (
        partial(wide_resnet34_10, num_classes=200),
        {"default_weights": None},
    ),
}
