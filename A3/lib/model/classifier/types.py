from typing import Any, Callable, Dict, Tuple

from .base import BaseClassifier
from .torch_builtin import (
    CLASSIFIERS_TORCH_IMAGENET,
    CLASSIFIERS_TORCH_SMALL_10,
    CLASSIFIERS_TORCH_SMALL_100,
    CLASSIFIERS_TORCH_SMALL_200,
)

CLASSIFIERS: Dict[
    str, Dict[str, Tuple[Callable[..., BaseClassifier], Dict[str, Any]]]
] = {
    "imagenet": {
        **CLASSIFIERS_TORCH_IMAGENET,
    },
    "tiny_imagenet": {
        **CLASSIFIERS_TORCH_SMALL_200,
    },
    "cifar10": {
        **CLASSIFIERS_TORCH_SMALL_10,
    },
    "cifar100": {
        **CLASSIFIERS_TORCH_SMALL_100,
    },
    "stl10": {
        **CLASSIFIERS_TORCH_SMALL_10,
    },
    "svhn": {
        **CLASSIFIERS_TORCH_SMALL_10,
    },
}
