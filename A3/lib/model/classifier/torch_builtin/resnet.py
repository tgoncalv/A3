from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple, Type, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from A3.core.types import Numeric
from A3.lib.model.classifier.a3m import A3M
from A3.lib.model.classifier.a3m_block import A3MBlock
from A3.lib.model.classifier.base import BaseClassifier

logger = logging.getLogger("__name__")


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(
            in_planes,
            planes,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    self.expansion * planes,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(
            planes, self.expansion * planes, kernel_size=1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(self.expansion * planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    self.expansion * planes,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet(BaseClassifier):
    def __init__(
        self,
        # traditional arguments
        block: Type[Union[BasicBlock, Bottleneck]],
        num_blocks: List[int],
        num_classes: int = 1000,
        # custom arguments
        a3m: A3M = A3M(),
        use_a3m: bool = False,
        a3m_components: Dict[str, Any] = {},
        **kwargs: Any,
    ):
        super(ResNet, self).__init__(num_classes=num_classes, **kwargs)
        self.in_planes = 64

        self.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.linear = nn.Linear(512 * block.expansion, num_classes)

        self._use_a3m = use_a3m
        if not use_a3m:
            return
        # self.a3m_layer1 = A3MBlock(a3m, 64, **a3m_components)
        # self.a3m_layer2 = A3MBlock(a3m, 128, **a3m_components)
        # self.a3m_layer3 = A3MBlock(a3m, 256, **a3m_components)
        self.a3m_layer4 = A3MBlock(a3m, 512, **a3m_components)

    def get_gradcam_target_layers(self) -> List[nn.Module]:
        if self._use_a3m and (self.mode_amp or self.mode_att):
            return [self.a3m_layer4]
        return [self.layer4[-1]]

    def get_kernel_to_viz(self) -> List[torch.Tensor]:
        if not self._use_a3m:
            return []
        res = [
            # self.a3m_layer1.a3m_conv.weight,
            # self.a3m_layer2.a3m_conv.weight,
            # self.a3m_layer3.a3m_conv.weight,
            self.a3m_layer4.a3m_conv.weight,
        ]
        return res  # type: ignore

    def _make_layer(
        self,
        block: Type[Union[BasicBlock, Bottleneck]],
        planes: int,
        num_blocks: int,
        stride: int = 1,
        # ) -> nn.ModuleList:
    ) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(
                block(in_planes=self.in_planes, planes=planes, stride=stride)
            )
            self.in_planes = planes * block.expansion
        # return nn.ModuleList(layers)
        return nn.Sequential(*layers)

    def get_intermediate_variables(self) -> Dict[str, List[Numeric]]:
        if not self._use_a3m:
            return {}
        res = {
            "alphas": [
                # self.a3m_layer1.a3m_alpha.item(),
                # self.a3m_layer2.a3m_alpha.item(),
                # self.a3m_layer3.a3m_alpha.item(),
                self.a3m_layer4.a3m_alpha.item(),
            ]
        }
        return res

    def _forward(
        self,
        x: torch.Tensor,
        get_viz: bool = False,
        get_all_viz: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Dict[str, Dict[str, torch.Tensor]]]:
        _use_a3m = self._use_a3m and (self.mode_amp or self.mode_att)
        fdict = defaultdict(dict)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        # if get_viz or get_all_viz:
        #     fdict["a3m_layer1"] = {"activation": out}
        # if _use_a3m:
        #     if get_viz or get_all_viz:
        #         out, _fdict = self.a3m_layer1.forward_with_viz(
        #             x=out,
        #             suppress=self.mode_att,
        #             is_eval=not self.mode_stochastic,
        #         )
        #         fdict["a3m_layer1"].update(_fdict)
        #     else:
        #         out = self.a3m_layer1(
        #             x=out,
        #             suppress=self.mode_att,
        #             is_eval=not self.mode_stochastic,
        #         )
        out = self.layer2(out)
        # if get_viz or get_all_viz:
        #     fdict["a3m_layer2"] = {"activation": out}
        # if _use_a3m:
        #     if get_viz or get_all_viz:
        #         out, _fdict = self.a3m_layer2.forward_with_viz(
        #             x=out,
        #             suppress=self.mode_att,
        #             is_eval=not self.mode_stochastic,
        #         )
        #         fdict["a3m_layer2"].update(_fdict)
        #     else:
        #         out = self.a3m_layer2(
        #             x=out,
        #             suppress=self.mode_att,
        #             is_eval=not self.mode_stochastic,
        #         )
        out = self.layer3(out)
        # if get_viz or get_all_viz:
        #     fdict["a3m_layer3"] = {"activation": out}
        # if _use_a3m:
        #     if get_viz or get_all_viz:
        #         out, _fdict = self.a3m_layer3.forward_with_viz(
        #             x=out,
        #             suppress=self.mode_att,
        #             is_eval=not self.mode_stochastic,
        #         )
        #         fdict["a3m_layer3"].update(_fdict)
        #     else:
        #         out = self.a3m_layer3(
        #             x=out,
        #             suppress=self.mode_att,
        #             is_eval=not self.mode_stochastic,
        #         )
        out = self.layer4(out)
        if get_viz or get_all_viz:
            fdict["a3m_layer4"] = {"activation": out}
        if _use_a3m:
            if get_viz or get_all_viz:
                out, _fdict = self.a3m_layer4.forward_with_viz(
                    x=out,
                    suppress=self.mode_att,
                    is_eval=not self.mode_stochastic,
                )
                fdict["a3m_layer4"].update(_fdict)
            else:
                out = self.a3m_layer4(
                    x=out,
                    suppress=self.mode_att,
                    is_eval=not self.mode_stochastic,
                )
        out = nn.AdaptiveAvgPool2d((1, 1))(out)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out, fdict


def _resnet(
    # traditional arguments
    block: Type[Union[BasicBlock, Bottleneck]],
    num_blocks: List[int],
    weights: Optional[str],
    pretrain_cls: bool = False,
    # custom arguments
    a3m: A3M = A3M(),
    use_a3m: bool = False,
    a3m_components: Dict[str, Any] = {},
    **kwargs: Any,
) -> ResNet:
    model = ResNet(
        block=block,
        num_blocks=num_blocks,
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


def resnet18(
    # traditional arguments
    weights: Optional[str] = None,
    # custom arguments
    a3m: A3M = A3M(),
    use_a3m: bool = False,
    a3m_components: Dict[str, Any] = {},
    **kwargs: Any,
) -> ResNet:
    # weights = ResNet18_Weights.verify(weights)
    return _resnet(
        block=BasicBlock,
        num_blocks=[2, 2, 2, 2],
        weights=weights,
        a3m=a3m,
        use_a3m=use_a3m,
        a3m_components=a3m_components,
        **kwargs,
    )


def resnet50(
    # traditional arguments
    weights: Optional[str] = None,
    # custom arguments
    a3m: A3M = A3M(),
    use_a3m: bool = False,
    a3m_components: Dict[str, Any] = {},
    **kwargs: Any,
) -> ResNet:
    # weights = ResNet18_Weights.verify(weights)
    return _resnet(
        block=Bottleneck,
        num_blocks=[3, 4, 6, 3],
        weights=weights,
        a3m=a3m,
        use_a3m=use_a3m,
        a3m_components=a3m_components,
        **kwargs,
    )
