import logging
from typing import Optional

import torch
import torch.nn as nn
from autoattack import AutoAttack

logger = logging.getLogger("__name__")


class AutoAttackWrapper(nn.Module):
    def __init__(
        self,
        target_model: nn.Module,
        norm: str = "Linf",
        eps: float = 8,
        version: str = "standard",
        attacks_to_run: Optional[list[str]] = None,
        log_path: str = "./autoattack_log.txt",
    ):
        """Wrapper for the AutoAttack method.

        Args:
            target_model (nn.Module): The model to attack.
            norm (str): The norm to use for the attack. Available options are
                "Linf", "L2", and "L1". Defaults to "Linf".
            eps (float): The maximum perturbation allowed. Defaults to 8.
            version (str): The version of AutoAttack to use. Available options
                are "standard", "plus", and "apgd". Defaults to "standard".
        """
        super().__init__()
        self.target_model = target_model
        self.auto_attack = AutoAttack(
            self.target_model,
            norm=norm,
            eps=eps / 255,
            version=version,
            verbose=False,
            log_path=log_path,
        )
        if attacks_to_run is None:
            logger.info(
                f"AutoAttackWrapper initialized with norm={norm}, eps={eps},"
                f" version={version}"
            )
        else:
            logger.info(
                f"AutoAttackWrapper initialized with norm={norm}, eps={eps},"
                f" version={version}, attacks_to_run={attacks_to_run}"
            )
            self.auto_attack.attacks_to_run = attacks_to_run

    def forward(
        self,
        imgs: torch.Tensor,
        labels: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        self.target_model.eval()
        with torch.no_grad():
            x_adv = self.auto_attack.run_standard_evaluation(
                imgs,
                labels,
                bs=imgs.size(0),
            )
        return x_adv
