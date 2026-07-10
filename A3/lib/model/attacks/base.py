import abc
import logging
from typing import Optional, TypeVar, Union

import torch
import torch.nn as nn

from .utils import Projector

T = TypeVar("T", bound="AttackBase")


logger = logging.getLogger("__name__")


class AttackBase:
    def __init__(
        self,
        target_model: nn.Module = nn.Module(),
        p_norm: Union[int, str] = "inf",
        p_method: Optional[str] = None,
        eps: float = -1,
    ) -> None:
        """Base class for all attacks.

        Args:
            target_model (nn.Module, Optional): The target model to attack, if
                accessible by the attack model.
            p_norm (Union[int, str]): The (L-p) norm to use for the projection.
                Defaults to 2.
            p_method (str, optional): The method to use for the projection, if
                using the infinity norm. Defaults to None.
            eps (float): The value of `eps` for the projection. Defaults to 16.
        """

        self._target_model = target_model
        self.projector = Projector(p_norm=p_norm, p_method=p_method, eps=eps)

    @property
    def eps(self) -> float:
        return self.projector.eps

    @property
    def device(self) -> torch.device:
        return self._device

    def to(self: T, device: torch.device) -> T:
        """Move all modules to the specified device."""
        self._device = device
        self._target_model.to(device)
        return self

    @abc.abstractmethod
    def forward(
        self,
        img_clean: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        pass

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
