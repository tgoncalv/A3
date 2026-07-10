import logging
import os
from typing import Any, Dict, Optional, Tuple

import torch

from A3.core.utils import get_existing_integers
from A3.core.vars import PRETRAINED_FILENAMES_PREFIX as PFP
from A3.core.vars import PRETRAINED_FILENAMES_SUFFIX as PFS

from .classifier import ClassifierFramework

logger = logging.getLogger("__name__")


def _custom_model_filename(
    path: str,
    model_name: str,
    epoch: Optional[int] = None,
    suffix: Optional[str] = None,
) -> str:
    filename = f"checkpoint_{model_name}"
    if suffix is not None:
        filename += f"_{suffix}"
    elif epoch is not None:
        filename += f"_{epoch:04d}"
    return os.path.join(path, f"{filename}.pth")


def _load_custom_model_state(
    filename: str,
    fallback_epoch: int,
) -> Tuple[int, float, Dict[str, Any]]:
    logger.info(f"Load pretrained model from {filename}")
    state_dict = torch.load(filename, map_location="cpu")
    epoch = state_dict.get("epoch", fallback_epoch)
    acc_mean = state_dict.get("acc_mean", 0.0)
    return epoch, acc_mean, state_dict


def load_custom_model(
    load_path: str,
    model_name: str,
    epoch: int,
    regex_pattern: Optional[str] = None,
    **kwargs,
):
    model_name = model_name.lower()
    state_dict: Optional[Dict[str, Any]] = None
    acc_mean = 0.0
    for filename in (
        _custom_model_filename(load_path, model_name),
        _custom_model_filename(load_path, model_name, suffix="best"),
    ):
        if os.path.exists(filename):
            epoch, acc_mean, state_dict = _load_custom_model_state(
                filename,
                fallback_epoch=max(0, epoch),
            )
            break

    if state_dict is None and epoch < 0:
        regex_pattern = "_".join([PFP, model_name, PFS])
        epochs = get_existing_integers(load_path, regex_pattern)
        if len(epochs) == 0:
            logger.info(
                "No existing pretrained file with the pattern"
                f" '{regex_pattern}'. Continue with the default model."
            )
            return 0, 0, *kwargs.values()
        epoch = epochs[-1]
    if state_dict is None:
        filename = _custom_model_filename(load_path, model_name, epoch=epoch)
        epoch, acc_mean, state_dict = _load_custom_model_state(
            filename,
            fallback_epoch=epoch,
        )
    for key, val in kwargs.items():
        if key == "acc_mean":
            acc_mean = state_dict.get("acc_mean", val)
        elif isinstance(val, ClassifierFramework):
            kwargs[key] = val.load_state_dict(
                state_dict["ClassifierFramework"][key]
            )
        else:
            logger.warning(
                f"{key} type hasn't been recognized (type: {type(val)})"
            )
    if "acc_mean" not in state_dict:
        logger.warning(
            "acc_mean not found in the loaded state_dict. Setting to 0.0."
        )
    return epoch, acc_mean, *kwargs.values()


def save_custom_model(
    save_path: str,
    model_name: str,
    epoch: int,
    acc_mean: float,
    suffix: Optional[str] = None,
    **kwargs,
) -> None:
    model_name = model_name.lower()
    state: Dict[Any, Any] = {
        "epoch": epoch,
        "acc_mean": acc_mean,
    }
    for key, val in kwargs.items():
        if isinstance(val, ClassifierFramework):
            if "ClassifierFramework" not in state:
                state["ClassifierFramework"] = {}
            state["ClassifierFramework"][key] = val.state_dict()
        else:
            logger.warning(
                f"{key} type hasn't been recognized (type: {type(val)})"
            )
    filename = _custom_model_filename(save_path, model_name, epoch, suffix)
    torch.save(state, filename)
    logger.info(f"Saved model epoch {epoch} as {filename}")
