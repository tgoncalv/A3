import logging

import torch
import torch.nn as nn

from A3.lib.model.attacks.base import AttackBase

logger = logging.getLogger("__name__")


class CarliniWagnerInf(AttackBase):
    def __init__(
        self,
        target_model: nn.Module,
        c: float = 1.0,  # Trade-off coefficient for cls vs. distortion
        kappa: float = 0.0,  # Confidence margin for misclassification
        lr: float = 0.01,  # Step size for optimizer (absolute)
        lr_rel: float = -1,  # Relative step size (as a fraction of epsilon)
        num_iter: int = 30,  # Number of gradient steps
        epsilon: float = 8,  # L-infinity norm budget
        early_stop: bool = True,  # Stop early if loss does not improve
    ):
        super().__init__(
            target_model=target_model,
            p_norm="inf",
            p_method="clamp",
            eps=epsilon,
        )
        self._c = c
        self._kappa = kappa
        # Determine step size: relative to epsilon if specified
        self._lr = lr if lr_rel < 0 else lr_rel * self.eps
        self._num_iter = num_iter
        self._early_stop = early_stop

    def _f(
        self, logits: torch.Tensor, target_labels: torch.Tensor
    ) -> torch.Tensor:
        """CW margin loss for L∞ attacks.

        Encourages the logit of the correct class to be smaller than the largest
        incorrect one by at least `kappa` (margin).
        """
        _onehot = torch.eye(logits.size(1), device=logits.device)[target_labels]
        real = torch.sum(_onehot * logits, dim=1)
        other = torch.max((1 - _onehot) * logits - _onehot * 1e4, dim=1)[0]
        return torch.clamp(real - other, min=-self._kappa)

    def forward(
        self,
        imgs: torch.Tensor,
        labels: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """Run the CW attack under L∞ constraint using PGD-style updates."""
        self._target_model.eval()

        imgs_pert = imgs.clone().detach()
        imgs_pert.requires_grad = True
        prev_loss = float("inf")

        optimizer = torch.optim.Adam([imgs_pert], lr=self._lr)

        for i in range(self._num_iter):
            optimizer.zero_grad()
            logits = self._target_model(imgs_pert, **kwargs)

            # Classification loss with confidence margin
            cls_loss = self._f(logits, labels).sum()

            # Total loss (L∞ constraint is enforced by projection, not penalty)
            loss = self._c * cls_loss
            loss.backward()
            optimizer.step()

            # Project to ε-ball around original images and clamp to [0, 1]
            imgs_pert.data = torch.max(
                torch.min(imgs_pert.data, imgs + self.eps),
                imgs - self.eps,
            )
            imgs_pert.data.clamp_(0.0, 1.0)

            # Early stopping if loss does not improve
            if self._early_stop and i % max(1, self._num_iter // 10) == 0:
                if loss.item() >= prev_loss:
                    break
                prev_loss = loss.item()

        return imgs_pert.detach()
