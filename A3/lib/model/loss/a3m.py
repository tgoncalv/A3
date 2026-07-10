from __future__ import annotations

import logging
from typing import Dict, Union

from .base import LossBase, LossParam
import torch

logger = logging.getLogger("__name__")


class LossA3M(LossBase):
    def __init__(
        self,
        # classification losses
        w_cls: float,
        type_cls: str,
        temp_cls: float,
        w_cls_nt: float,
        type_cls_nt: str,
        temp_cls_nt: float,
        # ranking loss
        w_rank: float,
        type_rank: str,
        margin_rank: float,
        temp_rank: float,
        # contrastive loss
        w_contrastive: float,
        type_contrastive: str,
        margin_contrastive: float,
        temp_contrastive: float,
        # TRADES/MART
        loss_trades: Dict[str, Union[str, float]],
        loss_mart: Dict[str, Union[str, float]],
        # custom
        a3m_att: bool = True,
        a3m_amp: bool = True,
        *args,
        **kwargs,
    ) -> None:
        """Loss handler for the A3M."""
        super().__init__(*args, **kwargs)
        self._a3m_att, self._a3m_amp = a3m_att, a3m_amp
        # fmt: off
        # classification losses
        self._cls = LossParam(w_cls, loss_type=type_cls, temperature=temp_cls)  # noqa
        self._cls_nt = LossParam(w_cls_nt, loss_type=type_cls_nt, temperature=temp_cls_nt) # noqa
        self._rank = LossParam(w_rank, loss_type=type_rank, margin=margin_rank, temperature=temp_rank)  # noqa
        self._contrastive = LossParam(w_contrastive, loss_type=type_contrastive, margin=margin_contrastive, temperature=temp_contrastive)  # noqa
        # TRADES/MART losses
        self._trades = LossParam(**loss_trades)  # pyright: ignore
        self._mart = LossParam(**loss_mart)  # pyright: ignore
        # fmt: on
        self._name = "L_A3M"
        logger.info(f"Setup LossA3M with parameters: {self.weights}")

    @property
    def use_nat(self) -> bool:
        """Return whether to use natural examples in the loss."""
        return super().use_nat or self._contrastive.active

    @property
    def weights(
        self,
    ) -> Dict[str, LossParam]:
        """Return the weights of the loss."""
        return {
            "cls": self._cls,
            "cls_nt": self._cls_nt,
            "rank": self._rank,
            "contrastive": self._contrastive,
            "trades": self._trades,
            "mart": self._mart,
        }

    def forward_cls_correct(self, logits_p: torch.Tensor, labels: torch.Tensor):
        if self._cls.active:
            loss, loss_dict = self.loss_cls(
                l_ref=labels,
                logits=logits_p / self._cls.temperature,
                loss_type=self._cls.loss_type,
                prefix="correct",
            )
            self.add_loss(loss, self._cls.w, loss_dict)

    def forward_trades_mart(
        self,
        logits_nat: torch.Tensor,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ):
        if self._trades.active and self._mart.active:
            raise ValueError("Both TRADES and MART losses cannot be used together.")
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

    def forward_cls_wrong(self, logits_n: torch.Tensor, labels: torch.Tensor):
        if self._cls_nt.active:
            loss, loss_dict = self.loss_cls(
                l_ref=labels,
                logits=logits_n / self._cls_nt.temperature,
                loss_type=self._cls_nt.loss_type,
                prefix="wrong",
                negative=True,
            )
            self.add_loss(loss, self._cls_nt.w, loss_dict)

    def forward_cls_dual(
        self,
        logits_p: torch.Tensor,
        logits_n: torch.Tensor,
        labels: torch.Tensor,
    ):
        if self._rank.active:
            loss, loss_dict = self.loss_ranking(
                labels=labels,
                logits_sup=logits_p,
                logits_inf=logits_n,
                loss_type=self._rank.loss_type,
                margin=self._rank.margin,
                temperature=self._rank.temperature,
            )
            self.add_loss(loss, self._rank.w, loss_dict)

    def forward_contrastive(
        self,
        logits: torch.Tensor,
        logits_p: torch.Tensor,
        logits_n: torch.Tensor,
        labels: torch.Tensor,
    ):
        if self._contrastive.active:
            loss, loss_dict = self.loss_contrastive(
                logits_anchor=logits,
                logits_sup=logits_p,
                logits_inf=logits_n,
                loss_type=self._contrastive.loss_type,
                margin=self._contrastive.margin,
                temperature=self._contrastive.temperature,
            )
            self.add_loss(loss, self._contrastive.w, loss_dict)

    def forward(
        self,
        logits_amp: torch.Tensor,
        logits_att: torch.Tensor,
        logits_att_nat: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        # initialize the loss tensor
        self.reset_loss()

        # When using att, the logits predictions should be correct
        if self._a3m_att:
            self.forward_cls_correct(
                logits_p=logits_att_nat if self._trades.active else logits_att,
                labels=labels,
            )
            if self.use_nat:
                self.forward_trades_mart(
                    logits_nat=logits_att_nat,
                    logits=logits_att,
                    labels=labels,
                )

        # When using amp, the logits predictions should be wrong
        if self._a3m_amp:
            self.forward_cls_wrong(logits_n=logits_amp, labels=labels)

        # using both amp and att
        if self._a3m_att and self._a3m_amp:
            self.forward_cls_dual(
                logits_p=logits_att,
                logits_n=logits_amp,
                labels=labels,
            )
        # using amp, att and natural att
        if self._a3m_att and self._a3m_amp and self.use_nat:
            self.forward_contrastive(
                logits=logits_att_nat,
                logits_p=logits_att,
                logits_n=logits_amp,
                labels=labels,
            )
        # return the mean loss
        return self.loss
