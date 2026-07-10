import logging
import os
from typing import Dict, Optional

from .base import BaseClassifier
from .types import CLASSIFIERS

logger = logging.getLogger("__name__")


class DatasetNotFound(Exception):
    """Exception raised when the dataset's name doesn't exist."""

    def __init__(self, name: str, available: Dict):
        super().__init__(
            f"'{name}' is not a valid dataset. The currently"
            f" supported ones are: {list(available.keys())}"
        )


class ModelNotFound(Exception):
    """Exception raised when the model's name doesn't exist."""

    def __init__(self, name: str, available: Dict):
        super().__init__(
            f"'{name}' is not a valid model name. The currently"
            f" supported models are: {list(available.keys())}"
        )


def load_classifier(
    name: str,
    dataset: str,
    weights: Optional[str] = None,
    **kwargs,
) -> BaseClassifier:
    """Load the specified classifier model.

    Args:
        name: Name of the classifier.
        dataset: Name of the dataset in which the classifier is defined.
        weights: Weights to load for the classifier.
    """
    classifier_name, dataset = name.lower(), dataset.lower()
    if dataset not in CLASSIFIERS:
        raise DatasetNotFound(dataset, CLASSIFIERS)
    if classifier_name not in CLASSIFIERS[dataset]:
        raise ModelNotFound(classifier_name, CLASSIFIERS[dataset])
    classifier, metadata = CLASSIFIERS[dataset][classifier_name]
    if weights is None:
        return classifier(**kwargs)
    if not os.path.isfile(weights):
        logger.warning(
            f"File '{weights}' not found. Trying to load the"
            f" default weights: {metadata['default_weights']}."
        )
        weights = metadata["default_weights"]
        raise FileNotFoundError(
            f"File '{weights}' not found. Using default weights deactivated."
        )
    return classifier(weights=weights, **kwargs)
