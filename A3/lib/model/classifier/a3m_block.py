import logging
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

from A3.lib.model.classifier.a3m import A3M

logger = logging.getLogger("__name__")


class A3MBlock(nn.Module):
    def __init__(
        self,
        a3m: A3M,
        planes: int,
        a3m_kernel: int = 1,
        a3m_bias: bool = True,
        a3m_alpha: bool = False,
        backprop: bool = True,
        keepstats: bool = False,
    ):
        super(A3MBlock, self).__init__()

        self._a3m = a3m
        self._a3m_kernel = a3m_kernel
        self._a3m_bias = a3m_bias
        self._a3m_use_alpha = a3m_alpha
        self._backprop = backprop
        self._keepstats = keepstats

        # prepare trainable parameters
        self.a3m_alpha = (
            torch.tensor(1)
            if not self._a3m_use_alpha
            else nn.Parameter(torch.tensor(0.5))
        )
        self.a3m_conv = nn.Linear(planes, planes)
        self.a3m_avg = nn.AdaptiveAvgPool2d((1, 1))

        logger.info(
            f"Initialized A3MBlock with: {planes=}, "
            f"{self._a3m_kernel=}, {self._a3m_bias=}, "
            f"{self._a3m_use_alpha=}"
        )

    def _forward(
        self,
        x: torch.Tensor,
        suppress: bool = True,
        is_eval: bool = True,
        get_viz: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        fdict = {}
        if self._keepstats:
            mu = x.mean(dim=(1, 2, 3), keepdim=True)
            # sigma = x.std(dim=(1, 2, 3), keepdim=True)
        x_mask = x
        if not self._backprop and self.a3m_conv.training:
            x_mask = x_mask.clone().detach()
        x_avg = self.a3m_avg(x_mask)
        x_mask = x_avg.view(x.size(0), -1)
        x_mask = self.a3m_conv(x_mask)
        x, _a3mdict = self._a3m(
            x=x,
            x_avg=x_avg,
            x_mask=x_mask,
            alpha=self.a3m_alpha,
            is_eval=is_eval,
            suppress=suppress,
            return_dict=get_viz,
        )
        if self._keepstats:
            _mu = x.mean(dim=(1, 2, 3), keepdim=True)
            x = x / (_mu + 1e-6) * mu
            # _sigma = x.std(dim=(1, 2, 3), keepdim=True)
            # x = (x - _mu) / (_sigma + 1e-6) * sigma + mu
            # x = F.relu(x)
        if get_viz:
            fdict.update(_a3mdict)
            fdict["pre_mask"] = x_mask
            _modname = "att_act" if suppress else "amp_act"
            fdict[_modname] = x
        return x, fdict

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self._forward(x, get_viz=False, **kwargs)[0]

    def forward_with_viz(
        self, x: torch.Tensor, **kwargs: Any
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        return self._forward(x, get_viz=True, **kwargs)
