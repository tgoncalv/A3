from __future__ import annotations

import logging
from typing import Dict, Union

import torch

from .base import LossBase, LossParam

logger = logging.getLogger("__name__")


class LossClassifier(LossBase):
    def __init__(
        self,
        w_cls: float,
        type_cls: str,
        loss_trades: Dict[str, Union[str, float]],
        loss_mart: Dict[str, Union[str, float]],
        *args,
        **kwargs,
    ) -> None:
        """Loss handler for the classifier."""
        super().__init__(*args, **kwargs)
        self._cls = LossParam(w_cls, loss_type=type_cls)
        self._trades = LossParam(**loss_trades)  # pyright: ignore
        self._mart = LossParam(**loss_mart)  # pyright: ignore
        self._validate_single_primary_loss(
            w_cls=w_cls,
            w_trades=loss_trades.get("weight"),
            w_mart=loss_mart.get("weight"),
        )
        self._name = "L_CLS"
        logger.info(f"Setup LossClassifier with parameters: {self.weights}")

    @staticmethod
    def _is_interfering_weight(weight: Union[str, float, None]) -> bool:
        return not (weight is None or isinstance(weight, str) or weight == 0)

    def _validate_single_primary_loss(
        self,
        w_cls: Union[str, float, None],
        w_trades: Union[str, float, None],
        w_mart: Union[str, float, None],
    ) -> None:
        active = [
            name
            for name, weight in {
                "loss_classifier.w_cls": w_cls,
                "loss_trades.weight": w_trades,
                "loss_mart.weight": w_mart,
            }.items()
            if self._is_interfering_weight(weight)
        ]
        if len(active) != 1:
            raise ValueError(
                "Exactly one classifier primary loss must have a nonzero "
                "weight among "
                "loss_classifier.w_cls, loss_trades.weight, and "
                f"loss_mart.weight. Active losses: {active or 'none'}."
            )

    @property
    def weights(
        self,
    ) -> Dict[str, LossParam]:
        """Return the weights of the loss."""
        return {
            "cls": self._cls,
            "trades": self._trades,
            "mart": self._mart,
        }

    def forward_cls(self, logits: torch.Tensor, labels: torch.Tensor):
        if self._cls.active:
            loss, loss_dict = self.loss_cls(
                l_ref=labels,
                logits=logits,
                loss_type=self._cls.loss_type,
                prefix=None,
            )
            self.add_loss(loss, self._cls.w, loss_dict)

    def forward_trades_mart(
        self,
        logits_nat: torch.Tensor,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ):
        if self._trades.active and self._mart.active:
            raise ValueError(
                "Both TRADES and MART losses cannot be used together."
            )
        if self._trades.active:
            loss, loss_dict = self.loss_trades(
                labels=labels,
                logits_nat=logits_nat,
                logits_adv=logits,
                w_ce=self._trades.w_ce,
                beta=self._trades.beta,
                prefix=None,
            )
            self.add_loss(loss, self._trades.w, loss_dict)
        if self._mart.active:
            loss, loss_dict = self.loss_mart(
                labels=labels,
                logits_nat=logits_nat,
                logits_adv=logits,
                w_ce=self._mart.w_ce,
                w_margin=self._mart.w_margin,
                beta=self._mart.beta,
                prefix=None,
            )
            self.add_loss(loss, self._mart.w, loss_dict)

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        logits_nat: torch.Tensor,
    ) -> torch.Tensor:
        # initialize the loss tensor
        self.reset_loss()
        self.forward_cls(logits=logits, labels=labels)
        if self._trades.active or self._mart.active:
            self.forward_trades_mart(
                logits_nat=logits_nat,
                logits=logits,
                labels=labels,
            )
        # return the mean loss
        return self.loss
