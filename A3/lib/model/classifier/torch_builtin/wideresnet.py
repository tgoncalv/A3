from __future__ import annotations

import logging
import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple, Type

import torch
import torch.nn as nn
import torch.nn.functional as F

from A3.core.types import Numeric
from A3.lib.model.classifier.a3m import A3M
from A3.lib.model.classifier.a3m_block import A3MBlock
from A3.lib.model.classifier.base import BaseClassifier

from .resnet import BasicBlock as BasicRes

logger = logging.getLogger("__name__")


class BasicBlock(nn.Module):
    def __init__(
        self,
        in_planes: int,
        out_planes: int,
        stride: int = 1,
        droprate: float = 0.0,
    ):
        super(BasicBlock, self).__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.relu1 = nn.ReLU()
        self.conv1 = nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_planes)
        self.relu2 = nn.ReLU()
        self.conv2 = nn.Conv2d(
            out_planes,
            out_planes,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.droprate = droprate
        self.equalInOut = in_planes == out_planes
        self.conv_shortcut = (
            nn.Conv2d(
                in_planes,
                out_planes,
                kernel_size=1,
                stride=stride,
                padding=0,
                bias=False,
            )
            if not self.equalInOut
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.equalInOut:
            out = self.relu1(self.bn1(x))
        else:
            x = self.relu1(self.bn1(x))
            out = x
        out = self.relu2(self.bn2(self.conv1(out)))
        if self.droprate > 0:
            out = F.dropout(out, p=self.droprate, training=self.training)
        out = self.conv2(out)
        return out + self.conv_shortcut(x)


class NetworkBlock(nn.Module):
    def __init__(
        self,
        n_layers: int,
        in_planes: int,
        out_planes: int,
        block: Type[BasicBlock],
        stride: int = 1,
        droprate: float = 0.0,
    ):
        super(NetworkBlock, self).__init__()
        self.layer = self._make_layer(
            n_layers,
            in_planes,
            out_planes,
            block,
            stride,
            droprate,
        )

    def _make_layer(
        self,
        n_layers: int,
        in_planes: int,
        out_planes: int,
        block: Type[BasicBlock],
        stride: int = 1,
        droprate: float = 0.0,
    ):
        layers = []
        for i in range(int(n_layers)):
            layers.append(
                block(
                    in_planes=in_planes if i == 0 else out_planes,
                    out_planes=out_planes,
                    stride=stride if i == 0 else 1,
                    droprate=droprate,
                )
            )
        return nn.Sequential(*layers)

    def forward(self, x):
        return self.layer(x)


class WideResNet(BaseClassifier):
    def __init__(
        self,
        # traditional arguments
        depth: int,
        widen_factor: int,
        droprate: float,
        num_classes: int = 1000,
        # custom arguments
        a3m: A3M = A3M(),
        use_a3m: bool = False,
        a3m_components: Dict[str, Any] = {},
        **kwargs: Any,
    ):
        super(WideResNet, self).__init__(num_classes=num_classes, **kwargs)
        n_channels = [
            16,
            16 * widen_factor,
            32 * widen_factor,
            64 * widen_factor,
        ]
        assert (depth - 4) % 6 == 0, "Depth should be 6n+4"
        n_layers = (depth - 4) // 6
        block = BasicBlock
        self.conv1 = nn.Conv2d(
            3,
            n_channels[0],
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.block1 = NetworkBlock(
            n_layers=n_layers,
            in_planes=n_channels[0],
            out_planes=n_channels[1],
            block=block,
            stride=1,
            droprate=droprate,
        )
        self.block2 = NetworkBlock(
            n_layers=n_layers,
            in_planes=n_channels[1],
            out_planes=n_channels[2],
            block=block,
            stride=2,
            droprate=droprate,
        )
        self.block3 = NetworkBlock(
            n_layers=n_layers,
            in_planes=n_channels[2],
            out_planes=n_channels[3],
            block=block,
            stride=2,
            droprate=droprate,
        )
        # self.n_channels = n_channels[3]
        self.bn1 = nn.BatchNorm2d(n_channels[3])
        self.relu = nn.ReLU()
        self.fc = nn.Linear(n_channels[3], num_classes)
        # self.fc = nn.Linear(n_channels[3] // 2, num_classes)
        # self.fc = nn.Linear(512, num_classes)
        # self.prelinear = nn.Sequential(
        #     nn.Conv2d(
        #         n_channels[3],
        #         n_channels[3],
        #         # n_channels[3] // 2,
        #         kernel_size=3,
        #         stride=1,
        #         padding=1,
        #         bias=False,
        #     ),
        #     nn.ReLU(),
        #     nn.Conv2d(
        #         n_channels[3],
        #         n_channels[3],
        #         # n_channels[3] // 2,
        #         # n_channels[3] // 2,
        #         kernel_size=3,
        #         stride=1,
        #         padding=1,
        #         bias=False,
        #     ),
        # )
        # self.prelinear = BasicRes(n_channels[3], n_channels[3])
        # self.prelinear = BasicRes(n_channels[3], n_channels[3] // 2)
        # self.prelinear = BasicRes(n_channels[3], 512)
        # self.prelinear = nn.Sequential(
        #     nn.Conv2d(
        #         n_channels[3],
        #         512,
        #         kernel_size=3,
        #         stride=1,
        #         padding=1,
        #         bias=False,
        #     ),
        #     nn.ReLU(),
        # )

        self._use_a3m = use_a3m
        if use_a3m:
            # self.a3m_layer1 = A3MBlock(a3m, n_channels[1], **a3m_components)
            # self.a3m_layer2 = A3MBlock(a3m, n_channels[2], **a3m_components)
            self.a3m_layer3 = A3MBlock(a3m, n_channels[3], **a3m_components)
            # self.a3m_layer3 = A3MBlock(a3m, n_channels[3] // 2, **a3m_components)
            # self.a3m_layer3 = A3MBlock(a3m, 512, **a3m_components)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear) and m.bias is not None:
                m.bias.data.zero_()

    def get_intermediate_variables(self) -> Dict[str, List[Numeric]]:
        if not self._use_a3m:
            return {}
        res = {
            "alphas": [
                # self.a3m_layer1.a3m_alpha.item(),
                # self.a3m_layer2.a3m_alpha.item(),
                self.a3m_layer3.a3m_alpha.item(),
            ]
        }
        return res

    def _forward(
        self,
        x: torch.Tensor,
        get_viz: bool = False,
        get_all_viz: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Dict[str, torch.Tensor]]]:
        _use_a3m = self._use_a3m and (self.mode_amp or self.mode_att)
        fdict = defaultdict(dict)
        out = self.conv1(x)
        out = self.block1(out)
        # if get_viz or get_all_viz:
        #     fdict["a3m_layer1"] = {"activation": out}
        # if _use_a3m:
        #     out, _fdict = self._forward_a3m(
        #         x=out,
        #         mask_layer=self.a3m_layer1,
        #         alpha=self.a3m_alpha1,
        #         get_viz=get_viz,
        #         get_all_viz=get_all_viz,
        #     )
        #     if get_viz or get_all_viz:
        #         fdict["a3m_layer1"].update(_fdict)
        out = self.block2(out)
        # if get_viz or get_all_viz:
        #     fdict["a3m_layer2"] = {"activation": out}
        # if _a3m:
        #     out, _fdict = self._forward_a3m(
        #         x=out,
        #         mask_layer=self.a3m_layer2,
        #         alpha=self.a3m_alpha2,
        #         get_viz=get_viz,
        #         get_all_viz=get_all_viz,
        #     )
        #     if get_viz or get_all_viz:
        #         fdict["a3m_layer2"].update(_fdict)
        out = self.block3(out)
        # out = self.relu(out)
        out = self.relu(self.bn1(out))
        # out = self.prelinear(out)
        if get_viz or get_all_viz:
            fdict["a3m_layer3"] = {"activation": out}
        if _use_a3m:
            if get_viz or get_all_viz:
                out, _fdict = self.a3m_layer3.forward_with_viz(
                    x=out,
                    suppress=self.mode_att,
                    is_eval=not self.mode_stochastic,
                )
                fdict["a3m_layer3"].update(_fdict)
            else:
                out = self.a3m_layer3(
                    x=out,
                    suppress=self.mode_att,
                    is_eval=not self.mode_stochastic,
                )
        out = F.adaptive_avg_pool2d(out, 1)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out, fdict


def _wideresnet(
    # traditional arguments
    depth: int,
    widen_factor: int,
    droprate: float,
    weights: Optional[str],
    pretrain_cls: bool = False,
    # custom arguments
    a3m: A3M = A3M(),
    use_a3m: bool = False,
    a3m_components: Dict[str, Any] = {},
    **kwargs: Any,
) -> WideResNet:
    model = WideResNet(
        depth=depth,
        widen_factor=widen_factor,
        droprate=droprate,
        a3m=a3m,
        use_a3m=use_a3m,
        a3m_components=a3m_components,
        **kwargs,
    )

    if weights is not None:
        # model.load_state_dict(weights.get_state_dict(progress=progress))
        state_dict = torch.load(weights, map_location="cpu")
        model.load_state_dict_cls(
            state_dict["ClassifierFramework"]["model"]["net_cls"],
            strict=True,
        )
        if not pretrain_cls and use_a3m:
            model.load_state_dict_a3m(
                state_dict["ClassifierFramework"]["model"]["net_a3m"],
                strict=False,
            )

    return model


def wide_resnet34_10(
    # traditional arguments
    weights: Optional[str] = None,
    # custom arguments
    a3m: A3M = A3M(),
    use_a3m: bool = False,
    a3m_components: Dict[str, Any] = {},
    **kwargs: Any,
) -> WideResNet:
    # weights = ResNet18_Weights.verify(weights)
    return _wideresnet(
        depth=34,
        widen_factor=10,
        droprate=0.0,
        weights=weights,
        a3m=a3m,
        use_a3m=use_a3m,
        a3m_components=a3m_components,
        **kwargs,
    )
