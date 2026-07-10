import abc
import logging
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

from A3.core.types import Numeric
from A3.lib.model.utils import Normalizer

logger = logging.getLogger("__name__")


class BaseClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int,
        normalize: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.mode_stochastic = False
        self.set_mask(amp=False, att=False)
        self._normalize = normalize
        self.normalizer: Normalizer

    @abc.abstractmethod
    def get_intermediate_variables(self) -> Dict[str, List[Numeric]]:
        raise NotImplementedError

    @abc.abstractmethod
    def get_gradcam_target_layers(self) -> List[nn.Module]:
        raise NotImplementedError

    @abc.abstractmethod
    def get_kernel_to_viz(self) -> List[torch.Tensor]:
        raise NotImplementedError

    def named_parameters_a3m(self) -> List[Tuple[str, nn.Parameter]]:
        return [
            (name, param)
            for name, param in self.named_parameters()
            if "a3m" in name
        ]

    def named_parameters_cls(self) -> List[Tuple[str, nn.Parameter]]:
        return [
            (name, param)
            for name, param in self.named_parameters()
            if "a3m" not in name
        ]

    def named_modules_a3m(self) -> List[Tuple[str, nn.Module]]:
        return [
            (name, module)
            for name, module in self.named_modules()
            if "a3m" in name
        ]

    def named_modules_cls(self) -> List[Tuple[str, nn.Module]]:
        return [
            (name, module)
            for name, module in self.named_modules()
            if "a3m" not in name
        ]

    def parameters_a3m(self) -> List[nn.Parameter]:
        return [param for _, param in self.named_parameters_a3m()]

    def parameters_cls(self) -> List[nn.Parameter]:
        return [param for _, param in self.named_parameters_cls()]

    def modules_a3m(self) -> List[nn.Module]:
        return [module for _, module in self.named_modules_a3m()]

    def modules_cls(self) -> List[nn.Module]:
        return [module for _, module in self.named_modules_cls()]

    def _load_state_dict_custom(
        self,
        state_dict: Dict[str, Any],
        named_modules: List[Tuple[str, nn.Module]],
        strict: bool = True,
        # ignore_list: Optional[List[str]] = None,
    ):
        missing_keys, unexpected_keys = [], []
        for name, module in named_modules:
            if name in state_dict:
                if len(list(module.children())) > 0:
                    continue  # skip non-leaf modules
                try:
                    missing, unexpected = module.load_state_dict(
                        state_dict[name], strict=False
                    )
                    missing_keys.extend(missing)
                    unexpected_keys.extend(unexpected)
                except Exception as e:
                    raise RuntimeError(
                        f"Error loading state_dict for {name}: {e}"
                    )
            else:
                missing_keys.append(name)

        if len(missing_keys) > 0 and strict:
            raise RuntimeError(
                f"Missing keys in modules: {missing_keys}. (found keys:"
                f" {state_dict.keys()}, unexpected keys: {unexpected_keys})"
            )
        if len(unexpected_keys) > 0 and strict:
            raise RuntimeError(f"Unexpected keys in modules: {unexpected_keys}")

    def load_state_dict_cls(
        self,
        state_dict: Dict[str, Any],
        strict: bool = True,
    ):
        return self._load_state_dict_custom(
            state_dict,
            self.named_modules_cls(),
            strict,
        )

    def load_state_dict_a3m(
        self,
        state_dict: Dict[str, Any],
        strict: bool = True,
    ):
        return self._load_state_dict_custom(
            state_dict,
            self.named_modules_a3m(),
            strict,
        )

    def activate_cls(self, activate: bool) -> None:
        for module in self.modules_cls():
            module.train(activate)
        for param in self.parameters_cls():
            param.requires_grad = activate

    def activate_a3m(self, activate: bool) -> None:
        for module in self.modules_a3m():
            module.train(activate)
        for param in self.parameters_a3m():
            param.requires_grad = activate

    def set_mask(
        self,
        amp: bool = False,
        att: bool = False,
    ) -> None:
        if amp and att:
            raise ValueError(f"Only one mode can be True. Got {amp=}, {att=}.")
        self.mode_amp = amp
        self.mode_att = att

    @abc.abstractmethod
    def _forward(
        self,
        x: torch.Tensor,
        get_viz: bool = False,
        get_all_viz: bool = False,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, Dict[str, Dict[str, torch.Tensor]]]:
        raise NotImplementedError

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        if self._normalize:
            x = self.normalizer(x)
        return self._forward(x, get_viz=False)[0]

    def forward_with_viz(
        self,
        x: torch.Tensor,
        all_viz: bool = False,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, Dict[str, Dict[str, torch.Tensor]]]:
        if self._normalize:
            x = self.normalizer(x)
        return self._forward(x, get_viz=True, get_all_viz=all_viz)
