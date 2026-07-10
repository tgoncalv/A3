from itertools import chain
import logging
from typing import Dict, Tuple, Type, Union, Optional

from A3.core.types import ArgsDict
from A3.lib.model.utils import ModuleNotFound, load_params

from .torch_builtin import (
    Adam,
    AdamW,
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    LinearLR,
    ReduceLROnPlateau,
    SGD,
    StepLR,
    MultiStepLR,
)

logger = logging.getLogger("__name__")

Optimizer = Union[Adam, AdamW, SGD]
Scheduler = Union[
    LinearLR,
    StepLR,
    ReduceLROnPlateau,
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    MultiStepLR,
]

OPTIMIZERS: Dict[str, Type[Optimizer]] = {
    "adam": Adam,
    "adamw": AdamW,
    "sgd": SGD,
}

OPTIMIZERS_PARAMS: Dict[str, Optional[str]] = {
    "adam": "Adam",
    "adamw": "AdamW",
    "sgd": "SGD",
}

SCHEDULERS: Dict[str, Tuple[Type[Scheduler], Optional[str]]] = {
    "linear": (LinearLR, "Linear"),
    "step": (StepLR, "Step"),
    "multistep": (MultiStepLR, "MultiStep"),
    "plateau": (ReduceLROnPlateau, "Plateau"),
    "cosine": (CosineAnnealingLR, "Cosine"),
    "cosine_restart": (CosineAnnealingWarmRestarts, "Cosine_Restart"),
}


def load_optimizer(
    optimizer_args: ArgsDict,
    args: ArgsDict,
    *params,
) -> Optimizer:
    """Load the specified optimizer."""
    optimizer_name = optimizer_args.name.lower()
    if optimizer_name not in OPTIMIZERS:
        raise ModuleNotFound(optimizer_name, OPTIMIZERS)
    opt_params = load_params(OPTIMIZERS_PARAMS[optimizer_name], args)
    # overwrite the loaded parameters with the ones from the optimizer_args
    for key, value in optimizer_args.items():
        if key in opt_params:
            opt_params[key] = value
    logger.info(
        f"Loading optimizer '{optimizer_name}', learning rate"
        f" {optimizer_args.lr} and parameters {opt_params}"
    )
    return OPTIMIZERS[optimizer_name](
        params=chain(*params),
        lr=optimizer_args.lr,
        **opt_params,
    )


def load_scheduler(
    optimizer: Optimizer,
    scheduler_args: ArgsDict,
    args: ArgsDict,
) -> Optional[Scheduler]:
    """Load the specified learning rate scheduler."""
    scheduler_name = scheduler_args.name.lower()
    if scheduler_name == "none":
        return None
    if scheduler_name not in SCHEDULERS:
        raise ModuleNotFound(scheduler_name, SCHEDULERS)
    scheduler, params = SCHEDULERS[scheduler_name]
    sched_params = load_params(params, args)
    # overwrite the loaded parameters with the ones from the scheduler_args
    for key, value in scheduler_args.items():
        if key in sched_params:
            sched_params[key] = value
    logger.info(
        f"Loading scheduler {scheduler_name} with parameters {sched_params}"
    )
    return scheduler(optimizer=optimizer, **sched_params)
