import torch
import torch.nn as nn

from A3.lib.model.attacks.base import AttackBase


class CarliniWagner(AttackBase):
    def __init__(
        self,
        target_model: nn.Module,
        c: float = 1.0,
        kappa: float = 0.0,
        lr: float = 0.01,
        num_iter: int = 30,
        early_stop: bool = True,
    ):
        """Carlini-Wagner Attack.

        Args:
            target_model: The model to attack.
            c: Weight of the loss function.
            kappa: Confidence of the adversarial examples.
            lr: Learning rate.
            num_iter: Number of iterations to perform.
            early_stop: Whether to stop early if the loss does not decrease.
        """
        super().__init__(target_model=target_model)
        self._c = c
        self._kappa = kappa
        self._lr = lr
        self._num_iter = num_iter
        self._early_stop = early_stop

    def _tanh_rescale(self, x: torch.Tensor) -> torch.Tensor:
        """Rescale tensor using tanh to bound the values between [0, 1]."""
        return (torch.tanh(x) + 1) / 2

    def _atanh_rescale(self, x: torch.Tensor) -> torch.Tensor:
        """Reverse the tanh rescaling transformation."""
        return torch.atanh(torch.clamp(x * 2 - 1, -1, 1))

    def _f(
        self,
        logits: torch.Tensor,
        target_labels: torch.Tensor,
    ) -> torch.Tensor:
        """Carlini-Wagner loss function to encourage misclassification with
        confidence kappa.

        Args:
            logits: Output logits from the model.
            target_labels: True labels for the batch.
        """
        _onehot = torch.eye(logits.size(1), device=logits.device)[target_labels]
        # compute the probability of the predicted label class versus the
        # maximum incorrect class
        _real = torch.sum(_onehot * logits, dim=1)
        _target = torch.max((1 - _onehot) * logits - _onehot * 10000, dim=1)[0]
        # maximize the difference between the two probabilities
        return torch.clamp(_real - _target, min=-self._kappa)

    def forward(
        self,
        imgs: torch.Tensor,
        labels: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Generate adversarial examples using the Carlini-Wagner L2 attack.

        Args:
            imgs: Clean images (input tensor).
            labels: Ground-truth labels.
        """
        self._target_model.eval()

        # Initialize perturbation variable in the tanh space
        w = self._atanh_rescale(imgs.clone().detach())
        w.requires_grad = True

        # Best L2 perturbation found
        best_l2 = float("inf") * torch.ones(imgs.size(0), device=imgs.device)
        best_adv = imgs.clone().detach()
        _prev_loss = float("inf")

        # Loss function and optimizer
        criterion_l2 = nn.MSELoss(reduction="none")
        optimizer = torch.optim.Adam([w], lr=self._lr)

        with torch.enable_grad():
            for _iter in range(self._num_iter):
                optimizer.zero_grad()

                # Rescale w back to image space
                x_adv = self._tanh_rescale(w)

                # Forward pass
                logits = self._target_model(x_adv, **kwargs)

                # CW loss: regularization term (L2 distance) + cls loss
                _loss_l2 = criterion_l2(x_adv, imgs).sum((1, 2, 3))
                loss = _loss_l2.sum() + self._c * self._f(logits, labels).sum()

                # Backward and update w
                loss.backward()
                optimizer.step()

                # Update best adversarial
                pred = logits.argmax(dim=1)
                mask = (_loss_l2 < best_l2) & (pred != labels)
                best_l2[mask] = _loss_l2[mask]
                best_adv[mask, :, :, :] = x_adv[mask, :, :, :].detach()

                # Early stopping
                if (
                    self._early_stop
                    and _iter % max(1, self._num_iter // 10) == 0
                ):
                    loss = loss.item()
                    if loss >= _prev_loss:
                        break
                    _prev_loss = loss

        return best_adv
