import torch.nn as nn

from .autoattack import AutoAttackWrapper


class SquareAttack(AutoAttackWrapper):
    def __init__(
        self, target_model: nn.Module, norm: str = "Linf", eps: float = 8
    ):
        super().__init__(
            target_model=target_model,
            norm=norm,
            eps=eps,
            version="custom",
            attacks_to_run=["square"],
        )


class APGD_CE(AutoAttackWrapper):
    def __init__(
        self, target_model: nn.Module, norm: str = "Linf", eps: float = 8
    ):
        super().__init__(
            target_model=target_model,
            norm=norm,
            eps=eps,
            version="custom",
            attacks_to_run=["apgd-ce"],
        )


class APGD_T(AutoAttackWrapper):
    def __init__(
        self, target_model: nn.Module, norm: str = "Linf", eps: float = 8
    ):
        super().__init__(
            target_model=target_model,
            norm=norm,
            eps=eps,
            version="custom",
            attacks_to_run=["apgd-t"],
        )


class FAB_T(AutoAttackWrapper):
    def __init__(
        self, target_model: nn.Module, norm: str = "Linf", eps: float = 8
    ):
        super().__init__(
            target_model=target_model,
            norm=norm,
            eps=eps,
            version="custom",
            attacks_to_run=["fab-t"],
        )
