from typing import Dict, Optional, Tuple, Type, Union
import os

import torch.nn as nn

from A3.core.types import ArgsDict
from A3.lib.model.classifier import load_classifier

from .base import AttackBase
from .method import (
    CW,
    FGSM,
    PGD,
    PGD20,
    PGD100,
    PGD_MART,
    PGD_TRADES,
    AutoAttackWrapper,
    CWi,
    SquareAttack,
    APGD_CE,
    APGD_T,
    FAB_T,
)

Attack = Union[AttackBase, AutoAttackWrapper]
AttacksDict = Dict[str, Attack]

ATTACKERS: Dict[str, Tuple[Type[Attack], str]] = {
    "fgsm": (FGSM, "FGSM"),
    "pgd": (PGD, "PGD"),
    "pgd20": (PGD20, "PGD20"),
    "pgd100": (PGD100, "PGD100"),
    "pgd_trades": (PGD_TRADES, "PGD_TRADES"),
    "pgd_mart": (PGD_MART, "PGD_MART"),
    "cw": (CW, "CW"),
    "cwi": (CWi, "CWi"),
    "autoattack": (AutoAttackWrapper, "AutoAttack"),
    "squareattack": (SquareAttack, "SquareAttack"),
    "apgd_ce": (APGD_CE, "APGD_CE"),
    "apgd_t": (APGD_T, "APGD_T"),
    "fab_t": (FAB_T, "FAB_T"),
}


def load_attacker(
    name: str,
    args: ArgsDict,
    whitebox_name: Optional[str] = None,
    target_model: nn.Module = nn.Module(),
    **kwargs,
) -> Attack:
    name = name.lower()
    if name not in ATTACKERS:
        raise ValueError(f"Attacker '{name}' not found.")
    _attack, _argsname = ATTACKERS[name]
    whitebox_model = target_model
    if whitebox_name is not None and whitebox_name.lower() != "self":
        whitebox_model = load_classifier(
            name=whitebox_name,
            dataset=args.dataset,
            weights=args.attackers_whitebox_weights,
        )
    if _argsname == "AutoAttack":
        args[_argsname]["log_path"] = os.path.join(args.output, "autoattack_log.txt")
    return _attack(
        target_model=whitebox_model,
        **args[_argsname],
        **kwargs,
    ).to(args.device)


def load_attackers(
    args: ArgsDict,
    target_model: nn.Module = nn.Module(),
    use_whitebox_and_blackbox: bool = True,
    **kwargs,
) -> AttacksDict:
    whitebox = args.attackers_whitebox
    res = {
        f"{name}_{whitebox}": load_attacker(
            name,
            args,
            whitebox,
            target_model,
            **kwargs,
        )
        for name in args.attackers
    }
    if use_whitebox_and_blackbox and whitebox != "self":
        res.update(
            {
                f"{name}_self": load_attacker(
                    name,
                    args,
                    "self",
                    target_model,
                    **kwargs,
                )
                for name in args.attackers
            }
        )
    return res
