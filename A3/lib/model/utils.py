from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import linalg as LA

from A3.core.types import ArgsDict

logger = logging.getLogger("__name__")


def mean_std(
    x: torch.Tensor,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Calculate the mean and std of `x`.

    Args:
        x: Input tensor.
        eps: Epsilon value to avoid division by zero.
    """
    B, C, _, _ = x.shape
    mean = x.view(B, C, -1).mean(dim=2)
    var = x.view(B, C, -1).var(dim=2) + eps
    std = var.sqrt()
    return mean.view(B, C, 1, 1), std.view(B, C, 1, 1)


def normalize(
    x: torch.Tensor,
    mean: Optional[torch.Tensor] = None,
    std: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Normalize `x` with `mean` and `std`. If the mean and std are not
    provided, they are calculated from `x`."""
    if mean is None or std is None:
        if mean is not None or std is not None:
            raise ValueError("mean and std must be both None or both not None.")
        mean, std = mean_std(x)
    return (x - mean) / std


class ModelNotFound(Exception):
    """Exception raised when the model's name doesn't exist."""

    def __init__(self, name: str, available: Dict):
        super().__init__(
            f"'{name}' is not a valid model name. The currently"
            f" supported models are: {list(available.keys())}"
        )


class ModuleNotFound(Exception):
    """Exception raised when the model's name doesn't exist."""

    def __init__(self, name: str, available: Dict):
        super().__init__(
            f"'{name}' is not a valid module name. The currently"
            f" supported module are: {list(available.keys())}"
        )


def load_params(name: Optional[str], args: ArgsDict) -> Dict[str, Any]:
    """Load the custom parameters for a specific module using the
    arguments in `args`."""
    if name is None or name not in args:
        logging.warning(
            f"Configuration for module `{name}` not found. Using default"
            " arguments."
        )
        return {}
    logging.info(f"Loading arguments for module `{name}`")
    return args[name]


def check_tensor_range(
    x: torch.Tensor,
    range: Tuple[Optional[float], Optional[float]] = (0, 1),
) -> None:
    """Verify that `x` has values in the accepted `range`.

    Args:
        x: The tensor to check.
        range: Tuple of (min, max) values for the range. If `None`, the
            value is not checked.
    """
    # ignore if using mac (compatibility issue)
    if str(x.device).startswith("mps"):
        return
    auth_min, auth_max = range  # authorized min and max values
    x_min, x_max = x.min(), x.max()
    if (auth_min is not None and x_min < auth_min) or (
        auth_max is not None and x_max > auth_max
    ):
        raise ValueError(
            f"Tensor values should be in range [{auth_min}, {auth_max}]"
            f" but got [{x_min}, {x_max}]"
        )


def remove_nan(x: torch.Tensor) -> torch.Tensor:
    """Replace nan values in `x` with 0."""
    n_nan = torch.isnan(x).sum()
    if n_nan == 0:
        return x
    logger.warning(
        f"Found {n_nan} nan values in the tensor. Replacing them with 0."
    )
    x[x != x] = 0
    return x


def normalize_feats(feats: List[torch.Tensor]) -> List[torch.Tensor]:
    """Perform per-channel normalization of the features `feats`."""
    feats = [feats] if not isinstance(feats, list) else feats
    feats_norm = []
    for f in feats:
        B, C, H, W = f.shape
        f_norm = f.reshape(B, C, -1)
        f_norm = LA.norm(f_norm, ord=2, dim=-1, keepdim=True)
        f_norm = f_norm.unsqueeze(-1).repeat(1, 1, H, W)
        f = f / (f_norm + 1e-8)
        f[f != f] = 0  # handle nan values
        feats_norm.append(f)
    return feats_norm


class Normalizer:
    def __init__(
        self,
        shape: Tuple[int, int] = (224, 224),
        num_channels: int = 3,
        mu: Optional[List[float]] = None,
        sigma: Optional[List[float]] = None,
    ) -> None:
        """Store and apply the necessary operations to add normalize an image.

        Args:
            shape: Shape of the images.
            num_channels: Number of channels
            mean: Mean value of the images.
            std: Variance of the images.
        """
        mu = [0.485, 0.456, 0.406] if mu is None else mu
        sigma = [0.229, 0.224, 0.225] if sigma is None else sigma
        self._device = torch.device("cpu")
        self._mu = torch.ones(1, num_channels, *shape)
        for idx in range(num_channels):
            self._mu[:, idx] *= mu[idx]
        self._sigma = torch.ones(1, num_channels, *shape)
        for idx in range(num_channels):
            self._sigma[:, idx] *= sigma[idx]
        logger.info(f"Load normalizer with mean={mu}, std={sigma}")

    def to(self, device: torch.device) -> Normalizer:
        self._device = device
        self._mu = self._mu.to(device)
        self._sigma = self._sigma.to(device)
        return self

    def train(self, mode: bool = True) -> Normalizer:
        self._train = mode
        return self

    def eval(self) -> Normalizer:
        return self.train(False)

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        check_tensor_range(x, (0, 1))
        return (x - self._mu) / self._sigma

    def undo(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self._sigma + self._mu
        check_tensor_range(x, (0, 1))
        return x

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.apply(x)


