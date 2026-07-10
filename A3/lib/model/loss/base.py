from __future__ import annotations

import abc
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class LossParam:
    def __init__(
        self,
        weight: Optional[float] = None,
        loss_type: Optional[str] = None,
        margin: Optional[float] = None,
        temperature: Optional[float] = None,
        **kwargs,
    ) -> None:
        self.w = weight
        self.loss_type = loss_type
        self.margin = margin
        self.temperature = 1 if temperature is None else temperature
        for k, v in kwargs.items():
            setattr(self, k, v)

        if temperature is not None and temperature <= 0:
            raise ValueError("Temperature should be positive")

    def __getattr__(self, name: str) -> Any:
        # Called only if attribute not found normally
        # Allows Pyright to treat any unknown attr as valid
        return self.__dict__.get(name, None)

    @property
    def w(self) -> float:
        return self._w

    @w.setter
    def w(self, weight: Optional[float]) -> None:
        if weight is None or isinstance(weight, str):
            self._active = False
            return
        self._active = True
        self._w = weight

    @property
    def active(self) -> bool:
        return self._active

    @property
    def loss_type(self) -> str:
        if not self.active:
            raise ValueError("Cannot access to type of a an inactive loss")
        return self._loss_type

    @loss_type.setter
    def loss_type(self, loss_type: Optional[str]) -> None:
        if loss_type is None:
            return
        self._loss_type = loss_type

    @property
    def margin(self) -> float:
        if not self.active:
            raise ValueError("Cannot access to margin of a an inactive loss")
        return self._margin

    @margin.setter
    def margin(self, margin: Optional[float]) -> None:
        if margin is None:
            return
        self._margin = margin

    @property
    def temperature(self) -> float:
        if not self.active:
            raise ValueError(
                "Cannot access to temperature of a an inactive loss"
            )
        return self._temperature

    @temperature.setter
    def temperature(self, temperature: Optional[float]) -> None:
        if temperature is None:
            return
        self._temperature = temperature

    def __str__(self) -> str:
        if not self.active:
            return "Inactive"
        res = f"LossParam(weight={self.w}"
        if hasattr(self, "_loss_type") and self._loss_type is not None:
            res += f", type={self._loss_type}"
        if hasattr(self, "_margin") and self._margin is not None:
            res += f", margin={self._margin}"
        if hasattr(self, "_temperature") and self._temperature is not None:
            res += f", temperature={self._temperature}"
        return f"{res})"

    def __repr__(self) -> str:
        return self.__str__()


class LossBase(nn.Module):
    def __init__(self) -> None:
        """Base class for loss modules."""
        super().__init__()
        self._device = torch.device("cpu")
        self.reset_loss()

        self._trades: LossParam
        self._mart: LossParam

    @property
    def use_nat(self) -> bool:
        _trades = self._trades.active if hasattr(self, "_trades") else False
        _mart = self._mart.active if hasattr(self, "_mart") else False
        return _trades or _mart

    @property
    @abc.abstractmethod
    def weights(self) -> Dict[str, float]:
        """Return the weights for the loss components."""
        raise NotImplementedError

    def to(self, device: torch.device) -> LossBase:
        self._device = device
        return self

    def reset_loss(self) -> None:
        self._loss_weights_sum = 0
        self._loss_list: List[torch.Tensor] = []
        self._loss_dict: Dict[str, float] = {}

    def new_empty_loss(self, size: Union[List[int], int]) -> torch.Tensor:
        size = [size] if isinstance(size, int) else size
        return torch.zeros(*size, requires_grad=True, device=self._device)

    def add_loss(
        self,
        new_loss: torch.Tensor,
        weight: float = 1.0,
        new_loss_dict: Optional[Dict[str, float]] = None,
    ) -> None:
        if new_loss.ndim > 1:
            raise ValueError(
                f"`new_loss` should be a 1D tensor, got shape {new_loss.shape}"
            )
        if weight != 0:
            self._loss_list.append(weight * new_loss.to(self._device))
            self._loss_weights_sum += weight
        if new_loss_dict:
            self._loss_dict.update(new_loss_dict)

    @property
    def loss(self) -> torch.Tensor:
        return (
            torch.stack(self._loss_list).sum()
            if self._loss_list
            else torch.tensor(0.0, device=self._device)
        )

    @property
    def loss_dict(self) -> Dict[str, float]:
        return self._loss_dict

    def loss_cls_individual(
        self,
        l_ref: torch.Tensor,
        logits: torch.Tensor,
        loss_type: str,
        label_smoothing: float = 0,
        logits_nat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if loss_type == "NONE":
            return torch.zeros(1, device=self._device)
        elif loss_type == "CE":
            if len(l_ref.shape) > 1:
                # in case that `l_ref` is logits, convert it to one-hot vector
                l_ref = l_ref.argmax(dim=1)
            return F.cross_entropy(
                logits,
                l_ref,
                reduction="none",
                label_smoothing=label_smoothing,
            ).view(logits.shape[0])
        elif loss_type == "CE_INV":
            if len(l_ref.shape) > 1:
                # in case that `l_ref` is logits, convert it to one-hot vector
                l_ref = l_ref.argmax(dim=1)
            # maximize high confidence in the correct class
            probs = F.softmax(logits, dim=1)
            correct_probs = probs.gather(1, l_ref.view(-1, 1)).squeeze(1)
            # + troch.log instead of -torch.log because we want to maximize it
            return torch.log(1 - correct_probs + 1e-12)
        elif loss_type == "KLD":
            # if `l_ref` is logits, convert it to probabilities
            if len(l_ref.shape) > 1:
                # clamp to avoid log(0)
                l_ref = F.softmax(l_ref, dim=1).clamp(min=1e-8)
            # else, transform the ground-truth labels to probabilities
            else:
                l_ref = F.one_hot(l_ref, num_classes=logits.shape[1]).float()
            return F.kl_div(
                F.log_softmax(logits, dim=1),
                l_ref,
                reduction="none",
            ).sum(dim=1)
        elif loss_type == "MSE":
            return F.mse_loss(
                logits,
                l_ref,
                reduction="none",
            ).sum(dim=1)
        elif loss_type == "COS":
            logits = F.normalize(logits, dim=1)
            l_ref = F.normalize(l_ref, dim=1)
            return (1 - (logits * l_ref)).sum(dim=1)
        raise ValueError(f"Invalid loss type {loss_type}")

    def loss_cls(
        self,
        l_ref: torch.Tensor,
        logits: torch.Tensor,
        loss_type: Optional[str] = None,
        filter: Optional[torch.Tensor] = None,
        prefix: Optional[str] = None,
        negative: bool = False,
        detach_ref: bool = True,
        label_smoothing: float = 0,
        get_second_best: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute the cross entropy loss between two tensors."""
        prefix = f"{self._name}" if prefix is None else f"{self._name}_{prefix}"
        loss_type = "CE" if loss_type is None else loss_type.upper()
        l_ref = l_ref.detach() if detach_ref else l_ref
        if get_second_best:
            # minimize the logits to the largest wrong class
            _top2 = logits.topk(2, dim=1, largest=True, sorted=True).indices
            _pred1, _pred2 = _top2[:, 0], _top2[:, 1]
            l_ref = torch.where(_pred1 == l_ref, _pred2, _pred1)
        loss = self.loss_cls_individual(
            l_ref,
            logits,
            loss_type,
            label_smoothing=label_smoothing,
        )
        if filter is None:
            loss = loss.mean()
        elif filter.sum() > 0:
            loss = (loss * filter).sum() / filter.sum()
        else:
            loss = torch.zeros(1, device=self._device)
        loss = -loss if negative else loss
        return loss, {f"{prefix}_{loss_type}": loss.item()}

    def loss_trades(
        self,
        labels: torch.Tensor,
        logits_nat: torch.Tensor,
        logits_adv: torch.Tensor,
        w_ce: float = 1.0,
        beta: float = 6.0,
        prefix: Optional[str] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Correct TRADES loss: CE(natural) + β * KL(adv || natural)."""
        prefix = f"{self._name}" if prefix is None else f"{self._name}_{prefix}"
        loss_nat = F.cross_entropy(logits_nat, labels)
        log_probs_adv = F.log_softmax(logits_adv, dim=1).clamp(
            min=-10000, max=0
        )
        probs_nat = F.softmax(logits_nat, dim=1).clamp(min=1e-12, max=1.0)
        loss_kl = F.kl_div(
            log_probs_adv,
            probs_nat,
            reduction="batchmean",
        )
        total_loss = w_ce * loss_nat + beta * loss_kl
        return total_loss, {
            f"{prefix}_trades_total": total_loss.item(),
            f"{prefix}_trades_nat_ce": loss_nat.item(),
            f"{prefix}_trades_robust_kl": loss_kl.item(),
        }

    def loss_mart(
        self,
        labels: torch.Tensor,
        logits_nat: torch.Tensor,
        logits_adv: torch.Tensor,
        w_ce: float = 1.0,
        w_margin: float = 1.0,
        beta: float = 6.0,
        prefix: Optional[str] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        prefix = f"{self._name}" if prefix is None else f"{self._name}_{prefix}"
        # Softmax probabilities
        p_nat = F.softmax(logits_nat.detach(), dim=1)
        p_adv = F.softmax(logits_adv, dim=1)

        # 1. Cross-entropy loss on adversarial examples---
        loss_ce = F.cross_entropy(logits_adv, labels)

        # 2. Margin loss: discourage overconfidence in incorrect predictions
        top2 = torch.topk(p_adv, k=2, dim=1).indices  # shape: (B, 2)
        new_y = torch.where(
            top2[:, 1] == labels,  # if 2nd top prediction is correct
            top2[:, 0],  # then use top-1 (wrong)
            top2[:, 1],  # otherwise use top-2
        )
        loss_margin = F.nll_loss(
            torch.log((1 - p_adv + 1e-12).clamp(min=1e-6)), new_y
        )

        # 3. KL divergence weighted by clean uncertainty
        log_p_adv = F.log_softmax(logits_adv, dim=1)
        kl_per_sample = F.kl_div(log_p_adv, p_nat, reduction='none').sum(dim=1)
        true_probs = p_nat.gather(1, labels.unsqueeze(1)).squeeze(1)
        loss_kl = (kl_per_sample * (1.0 - true_probs)).mean()

        total_loss = w_ce * loss_ce + w_margin * loss_margin + beta * loss_kl
        return total_loss, {
            f"{prefix}_mart_total": total_loss.item(),
            f"{prefix}_mart_ce_adv": loss_ce.item(),
            f"{prefix}_mart_margin": loss_margin.item(),
            f"{prefix}_mart_kl": loss_kl.item(),
        }

    def loss_ranking(
        self,
        labels: torch.Tensor,
        logits_sup: torch.Tensor,
        logits_inf: torch.Tensor,
        loss_type: str = "logits",
        margin: float = 0.1,
        temperature: float = 1.0,
        prefix: Optional[str] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute the ranking loss between two tensors.
        The confidence of `logits_sup` for the correct class should be higher
        than the confidence of `logits_inf` for the correct class by a margin.
        """
        prefix = f"{self._name}" if prefix is None else f"{self._name}_{prefix}"
        if loss_type not in {
            "logits",
            "conf",
            "logits_norm",
            "log_softmax",
            "softplus",
            "ce",
            "ce_inv",
            "ce_norm",
        }:
            raise ValueError(
                f"Invalid ranking type '{loss_type}'. Use 'logits' or 'conf'."
            )
        if loss_type == "conf":
            # logits --> conf (variable name is kept to `logits`)
            logits_sup = F.softmax(logits_sup / temperature, dim=1)
            logits_inf = F.softmax(logits_inf / temperature, dim=1)
        elif loss_type == "log_softmax":
            # equivalent to the NLL loss == cross-entropy
            logits_sup = -F.log_softmax(logits_sup / temperature, dim=1)
            logits_inf = -F.log_softmax(logits_inf / temperature, dim=1)
        elif loss_type == "logits_norm":
            logits_sup = F.normalize(logits_sup, dim=1)
            logits_inf = F.normalize(logits_inf, dim=1)

        # shape: (B, C)  -->  (B)
        if loss_type == "ce":
            # Compute cross-entropy directly (higher = worse)
            val_sup = F.cross_entropy(logits_sup, labels, reduction="none")
            val_inf = F.cross_entropy(logits_inf, labels, reduction="none")
            # margin is in [0, 1] so we want to scale it accordingly
            margin = margin * torch.abs(val_sup - val_inf).mean().item()
        elif loss_type == "ce_norm":
            # Compute cross-entropy directly (higher = worse)
            val_sup = F.cross_entropy(logits_sup, labels, reduction="none")
            val_inf = F.cross_entropy(logits_inf, labels, reduction="none")
            val_min = torch.min(val_sup, val_inf)
            val_max = torch.max(val_sup, val_inf)
            # min-max normalize to [0, 1] based on both val_sup and val_inf
            val_sup = (val_sup - val_min) / (val_max - val_min + 1e-12)
            val_inf = (val_inf - val_min) / (val_max - val_min + 1e-12)
        elif loss_type == "ce_inv":
            val_sup = (
                F.softmax(logits_sup, dim=1)
                .gather(1, labels.view(-1, 1))
                .squeeze(1)
            )
            val_inf = (
                F.softmax(logits_inf, dim=1)
                .gather(1, labels.view(-1, 1))
                .squeeze(1)
            )

            # same as CE
            val_sup = -torch.log(val_sup + 1e-12)
            # penalize high confidence in val_inf
            val_inf = -torch.log(1 - val_inf + 1e-12)
            # we want to minimize val_sup + val_inf
            # but later we will do val_inf - val_sup + margin
            # so we negate val_inf here
            val_inf = -val_inf
        else:
            # Compare only the logit (or confidence) for the correct class
            labels = labels.view(-1, 1)
            val_sup = logits_sup.gather(1, labels).squeeze(1)
            val_inf = logits_inf.gather(1, labels).squeeze(1)

        # Ranking loss: we want val_sup > val_inf + margin
        if loss_type == "softplus":
            loss = F.softplus((val_inf - val_sup + margin) / temperature)
        elif loss_type in ["ce", "ce_norm"]:
            loss = torch.clamp(val_sup - val_inf + margin, min=0)
        else:
            loss = torch.clamp(val_inf - val_sup + margin, min=0)

        loss_mean = loss.mean()
        return loss_mean, {f"{prefix}_{loss_type}": loss_mean.item()}

    def loss_contrastive(
        self,
        logits_anchor: torch.Tensor,
        logits_sup: torch.Tensor,
        logits_inf: torch.Tensor,
        loss_type: str = "margin",
        margin: float = 0.1,
        temperature: float = 1.0,
        prefix: str = "contrastive",
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Contrastive loss between three tensors:
        Anchor should be closer to `logits_sup` than `logits_inf`.

        Available `loss_type` options:
            - margin: hinge-based contrastive loss
            - softplus: smooth version using softplus
            - logistic: log(1 + exp(...)) logistic contrastive loss
            - cosine: cosine similarity loss
            - l2: Euclidean (L2) distance-based loss
        """
        if loss_type not in {
            "margin",
            "softplus",
            "logistic",
            "cosine",
            "l2",
            "logistic_cosine",
        }:
            raise ValueError(f"Invalid loss_type '{loss_type}'")
        if loss_type == "cosine":
            sim_sup = F.cosine_similarity(logits_anchor, logits_sup, dim=1)
            sim_inf = F.cosine_similarity(logits_anchor, logits_inf, dim=1)
            sim_sup = torch.exp(-sim_sup / temperature)
            sim_inf = torch.exp(-sim_inf / temperature)
            # loss = torch.clamp(sim_inf - sim_sup + margin, min=0)
            loss = -torch.log(sim_sup / (sim_sup + sim_inf + 1e-12))
        elif loss_type == "l2":
            d_sup = F.mse_loss(
                logits_anchor, logits_sup, reduction="none"
            ).mean(dim=1)
            d_inf = F.mse_loss(
                logits_anchor, logits_inf, reduction="none"
            ).mean(dim=1)
            loss = torch.clamp(d_sup - d_inf + margin, min=0)
        elif loss_type == "logistic_cosine":
            sim_sup = F.cosine_similarity(logits_anchor, logits_sup, dim=1)
            sim_inf = F.cosine_similarity(logits_anchor, logits_inf, dim=1)
            loss = torch.log1p(
                torch.exp((sim_inf - sim_sup + margin) / temperature)
            )
        else:
            # Default to Euclidean distance (or logits diff norm)
            dist_sup = F.pairwise_distance(logits_anchor, logits_sup)
            dist_inf = F.pairwise_distance(logits_anchor, logits_inf)

            if loss_type == "margin":
                loss = torch.clamp(dist_sup - dist_inf + margin, min=0)
            elif loss_type == "softplus":
                loss = F.softplus((dist_sup - dist_inf + margin) / temperature)
            elif loss_type == "logistic":
                loss = torch.log1p(
                    torch.exp((dist_sup - dist_inf + margin) / temperature)
                )

        loss_mean = loss.mean()
        return loss_mean, {f"{prefix}_{loss_type}": loss_mean.item()}
