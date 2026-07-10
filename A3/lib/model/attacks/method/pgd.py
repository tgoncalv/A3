import logging
from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from A3.lib.model.attacks.base import AttackBase

logger = logging.getLogger("__name__")


class PGD(AttackBase):
    def __init__(
        self,
        target_model: nn.Module,
        p_norm: Union[int, str] = 2,
        p_method: Optional[str] = None,
        eps: float = 8,
        alpha: float = 0.01,
        alpha_rel: float = -1,
        num_iter: int = 10,
        random_start: bool = True,
    ):
        super().__init__(
            target_model=target_model,
            p_norm=p_norm,
            p_method=p_method,
            eps=eps,
        )
        self._alpha = alpha if alpha_rel < 0 else alpha_rel * self.eps
        self._num_iter = num_iter
        self._random_start = random_start
        logger.info(
            f"PGD: alpha={self._alpha}, num_iter={self._num_iter},"
            f" random_start={self._random_start}, eps={self.eps},"
        )

    def _init_noise(self, imgs: torch.Tensor) -> torch.Tensor:
        if not self._random_start:
            return imgs.clone()
        _delta = torch.empty_like(imgs).uniform_(-self.eps, self.eps)
        img_pert = imgs + _delta.to(imgs.device)
        img_pert = self.projector(img_clean=imgs, img_pert=img_pert)
        img_pert.clamp_(0, 1)
        return img_pert

    def _compute_loss(
        self,
        img_nat: torch.Tensor,
        img_pert: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        pred = self._target_model(img_pert)
        return F.cross_entropy(pred, labels)

    def forward(
        self,
        imgs: torch.Tensor,
        labels: torch.Tensor,
        invert: bool = False,
    ) -> torch.Tensor:
        self._target_model.eval()
        img_nat = imgs.detach()
        img_pert = self._init_noise(imgs)
        img_pert.requires_grad = True

        with torch.enable_grad():
            for _ in range(self._num_iter):
                loss = self._compute_loss(img_nat, img_pert, labels)
                grads = torch.autograd.grad(
                    loss,
                    img_pert,
                    grad_outputs=None,
                    only_inputs=True,
                    create_graph=False,
                )[0]
                # img_pert.data += self._alpha * torch.sign(grads.data)
                img_pert.data += (
                    # -1: minimize loss; 1: maximize loss
                    (-1 if invert else 1)
                    * self._alpha
                    * torch.sign(grads.data)
                )
                img_pert = self.projector(img_clean=imgs, img_pert=img_pert)
                img_pert.clamp_(0, 1)
        return img_pert.detach()


class PGD20(PGD):
    def __init__(
        self,
        target_model: nn.Module,
        p_norm: Union[int, str] = 2,
        p_method: Optional[str] = None,
        eps: float = 8,
        alpha: float = 0.01,
        alpha_rel: float = -1,
    ):
        super().__init__(
            target_model=target_model,
            p_norm=p_norm,
            p_method=p_method,
            eps=eps,
            alpha=alpha,
            alpha_rel=alpha_rel,
            num_iter=20,  # Fixed number of iterations
            random_start=True,  # Random start is always True for PGD20
        )


class PGD100(PGD):
    def __init__(
        self,
        target_model: nn.Module,
        p_norm: Union[int, str] = 2,
        p_method: Optional[str] = None,
        eps: float = 8,
        alpha: float = 0.01,
        alpha_rel: float = -1,
    ):
        super().__init__(
            target_model=target_model,
            p_norm=p_norm,
            p_method=p_method,
            eps=eps,
            alpha=alpha,
            alpha_rel=alpha_rel,
            num_iter=100,  # Fixed number of iterations
            random_start=True,  # Random start is always True for PGD100
        )


class PGD_TRADES(PGD):
    def __init__(
        self,
        target_model: nn.Module,
        p_norm: Union[int, str] = 2,
        p_method: Optional[str] = None,
        eps: float = 8,
        alpha: float = 0.01,
        alpha_rel: float = -1,
        num_iter: int = 10,
        random_start: bool = True,
    ):
        """PGD Attack with TRADES loss (KL divergence)."""
        super().__init__(
            target_model=target_model,
            p_norm=p_norm,
            p_method=p_method,
            eps=eps,
            alpha=alpha,
            alpha_rel=alpha_rel,
            num_iter=num_iter,
            random_start=random_start,
        )

    def _compute_loss(
        self,
        img_nat: torch.Tensor,
        img_pert: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        logits_adv = self._target_model(img_pert)
        logits_nat = self._target_model(img_nat)
        return F.kl_div(
            F.log_softmax(logits_adv, dim=1),
            F.softmax(logits_nat, dim=1),
            reduction='batchmean',
        )


class PGD_MART(PGD):
    def __init__(
        self,
        target_model: nn.Module,
        p_norm: Union[int, str] = 2,
        p_method: Optional[str] = None,
        eps: float = 8,
        alpha: float = 0.01,
        alpha_rel: float = -1,
        num_iter: int = 10,
        random_start: bool = True,
        beta: float = 6.0,
    ):
        """PGD Attack with MART-style loss."""
        self._beta = beta
        super().__init__(
            target_model=target_model,
            p_norm=p_norm,
            p_method=p_method,
            eps=eps,
            alpha=alpha,
            alpha_rel=alpha_rel,
            num_iter=num_iter,
            random_start=random_start,
        )

    def _compute_loss(
        self,
        img_nat: torch.Tensor,
        img_pert: torch.Tensor,
        labels: torch.Tensor,
        beta: float = 6.0,
    ) -> torch.Tensor:
        # Get logits
        logits_nat = self._target_model(img_nat).detach()
        logits_adv = self._target_model(img_pert)

        # Probabilities
        p_nat = F.softmax(logits_nat, dim=1)  # (B, C)
        p_adv = F.softmax(logits_adv, dim=1)

        # CE loss (on adversarial example)
        loss_ce = F.cross_entropy(logits_adv, labels)

        # Margin loss
        # Find second most probable class (not the true one)
        top2 = torch.topk(p_adv, k=2, dim=1).indices  # (B, 2)
        new_y = torch.where(
            top2[:, 0] == labels, top2[:, 1], top2[:, 0]
        )  # second-wrong class

        # Negative log-likelihood on incorrect class
        margin_loss = F.nll_loss(torch.log(1.0001 - p_adv + 1e-12), new_y)

        # KL Divergence (weighted)
        log_prob_adv = F.log_softmax(logits_adv, dim=1)
        kl_div = F.kl_div(log_prob_adv, p_nat, reduction='none').sum(
            dim=1
        )  # per-sample KL

        # Weight by confidence on true class in natural logits
        p_nat_y = p_nat.gather(1, labels.unsqueeze(1)).squeeze()
        loss_kl = (kl_div * (1.0 - p_nat_y)).mean()

        return loss_ce + margin_loss + self._beta * loss_kl
