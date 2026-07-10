import logging
from typing import Optional, Union

import torch.nn as nn

from .pgd import PGD

logger = logging.getLogger("__name__")

class FGSM(PGD):
    def __init__(
        self,
        target_model: nn.Module,
        p_norm: Union[int, str] = "inf",
        p_method: Optional[str] = "clamp",
        eps: float = 8,
    ):
        super().__init__(
            target_model=target_model,
            p_norm=p_norm,
            p_method=p_method,
            eps=eps,
            alpha=eps,  # FGSM uses the full epsilon in one step
            alpha_rel=-1,
            num_iter=1,  # Only one step
            random_start=False,  # No random start
        )
        logger.info(f"FGSM (from PGD): eps={self.eps}")
