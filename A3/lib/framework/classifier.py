import logging
from fvcore.nn import FlopCountAnalysis, parameter_count_table
import os
from collections import defaultdict
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Tuple,
    TypeVar,
    Union,
    cast,
)

import torch
import torch.nn as nn
import torchinfo

from A3.core.types import ArgsDict, Numeric
from A3.lib.dataset.loader import MetaLoader
from A3.lib.model.attacks import AttackBase, AttacksDict, load_attacker
from A3.lib.model.classifier import load_classifier
from A3.lib.model.classifier.a3m import A3M
from A3.lib.model.classifier.base import BaseClassifier
from A3.lib.model.loss import LossA3M, LossClassifier
from A3.lib.model.optimizer import (
    Optimizer,
    ReduceLROnPlateau,
    load_optimizer,
    load_scheduler,
)
from A3.lib.model.utils import Normalizer, check_tensor_range

from .base import BaseFramework

logger = logging.getLogger("__name__")
T = TypeVar("T", bound="ClassifierFramework")


class ClassifierFramework(BaseFramework):
    def __init__(self) -> None:
        super().__init__()
        self.img = torch.Tensor()
        self.logits = torch.Tensor()
        self.labels = torch.Tensor()
        self.net: BaseClassifier
        self.adversarial: Optional[AttackBase] = None

    @property
    def classifier_name(self) -> str:
        res = f"{self._classifier_name}_{self._dataset}"
        if self._pretrain_cls or self._finetune_a3m:
            res += f"_pretraincls_{self._pretrain_weight}"
            if self._pretrain_cls:
                return res
            res += f"_{int(self._pretrain_epochs):04d}"
        if self.use_a3m:
            res += "_a3m"
        res += f"_k{self._a3m_components.a3m_kernel}"
        if self._a3m_components.a3m_bias:
            res += "_bias"
        if not self._a3m_components.backprop:
            res += "_nobackprop"
        if self._a3m_components.keepstats:
            res += "_keepStats"
        return res

    @property
    def a3m_configs(self) -> Dict[str, Union[int, float]]:
        if not self.use_a3m:
            return {}
        res = self._a3m.__dict__.copy()
        # transform non-JSON serializable objects to string
        res["act"] = str(res["act"])
        return res

    def setup(self: T, metaloader: MetaLoader, args: ArgsDict) -> T:
        """Setup all modules."""
        # pretrain/finetune
        self._pretrain_cls = args.pretrain_cls
        self._pretrain_weight = args.pretrain_weight
        self._pretrain_epochs = args.pretrain_epochs
        self._finetune_a3m = args.finetune_a3m
        # Activation Amplification and Attenuation Module (A3M)
        self.use_a3m = args.use_a3m and not self._pretrain_cls
        self._a3m = A3M(**args.A3M)
        self._a3m_components = args.a3m_components
        # classifier
        self._dataset = args.dataset
        self._classifier_name = args.base_classifier
        self._normalize = args.normalize
        logger.info(f"Load classifier: {self.classifier_name}")
        if self._pretrain_cls:
            self.net = load_classifier(
                self._classifier_name,
                self._dataset,
                normalize=self._normalize,
            )
        else:
            _weights = None
            if self._finetune_a3m and args.training:
                _weights = (
                    f"checkpoint_{self._classifier_name}_{self._dataset}"
                    f"_pretraincls_{args.pretrain_weight}"
                    f"_{int(args.pretrain_epochs):04d}.pth"
                )
                _weights = os.path.join(args.pretrain_weight_path, _weights)
            self.net = load_classifier(
                self._classifier_name,
                self._dataset,
                normalize=self._normalize,
                weights=_weights,
                pretrain_cls=self._finetune_a3m,
                a3m=self._a3m,
                use_a3m=self.use_a3m,
                a3m_components=self._a3m_components,
            )
        # optimizer
        param_cls = self.net.parameters_cls()
        # param_cls = list(filter(lambda p: p.requires_grad, param_cls))
        self._opt_cls = load_optimizer(args.optimizer_cls, args, param_cls)
        if self.use_a3m:
            param_a3m = self.net.parameters_a3m()
            # param_a3m = list(filter(lambda p: p.requires_grad, param_a3m))
            self._opt_a3m = load_optimizer(args.optimizer_a3m, args, param_a3m)
        # normalizer
        self.net.normalizer = Normalizer(
            shape=metaloader.input_size,
            num_channels=metaloader.n_channels,
            mu=metaloader.mean,
            sigma=metaloader.std,
        )
        # learning rate scheduler
        self._scheduler_cls = load_scheduler(
            self._opt_cls,
            args.scheduler_cls,
            args,
        )
        if self.use_a3m:
            self._scheduler_a3m = load_scheduler(
                self._opt_a3m,
                args.scheduler_a3m,
                args,
            )
        # criterion
        self._criterion_cls = LossClassifier(
            **args.loss_classifier,
            loss_trades=args.loss_trades,
            loss_mart=args.loss_mart,
        )
        if self.use_a3m:
            self._criterion_a3m = LossA3M(
                **args.loss_a3m,
                loss_trades=args.loss_trades,
                loss_mart=args.loss_mart,
            )
        return self

    def set_adversarial(self, args: ArgsDict, attackers: AttacksDict) -> None:
        name = args.adversarial_training
        if f"{name}_self" not in attackers:
            attackers[f"{name}_self"] = load_attacker(
                name,
                args,
                whitebox_name="self",
                target_model=self.net,
            )
        self.adversarial = cast(AttackBase, attackers[f"{name}_self"])

    def summary(self, indent: int = 0) -> str:
        """Return a summary text of the model."""
        tab = " " * 4 * (indent)
        info = f"\n{tab}".join(
            [
                # TODO: make better typing for self._model
                self.net.summary(indent + 1),  # type: ignore
            ]
        )
        return f"\n### Model summary ({self.__class__.__name__}) ###\n{info}"

    def forward_summary(self, input: torch.Tensor) -> None:
        """Print a summary of the model when feeding specific input.
        This helps getting valuable information about the intermediate
        I/O tensor shapes.
        """
        # reduce to a single image batch
        input = input[:1]
        input = input.to(self._device, non_blocking=True)
        col_names = [
            "kernel_size",
            "input_size",
            "output_size",
            "num_params",
        ]
        col_width = 20
        depth = 10
        self.set_mask(att=True)
        summary = torchinfo.summary(
            self.net,
            input_data=[input],
            cache_forward_pass=True,
            col_names=col_names,
            col_width=col_width,
            depth=depth,
            verbose=0,
        )
        logger.info(summary)

        # FLOPs ansd parameter count
        try:
            self.net.eval()
            flops = FlopCountAnalysis(self.net, input)
            flop_total = flops.total()
            params = parameter_count_table(self.net)

            logger.info(f"Total FLOPs: {flop_total / 1e9:.8f} GFLOPs")
            logger.info("Parameter Count:\n" + params)
        except Exception as e:
            logger.warning(f"fvcore FLOP analysis failed: {e}")

    @property
    def optimizers(self) -> Dict[str, Optimizer]:
        res = {
            "opt_cls": self._opt_cls,
        }
        if self.use_a3m:
            res["opt_a3m"] = self._opt_a3m
        return res

    @property
    def criterions(self) -> Dict[str, nn.Module]:
        res = {
            "criterion_cls": self._criterion_cls,
        }
        if self.use_a3m:
            res["criterion_a3m"] = self._criterion_a3m
        return res  # type: ignore

    @property
    def tensors(self) -> Dict[str, Union[List[torch.Tensor], torch.Tensor]]:
        return {
            "input": self.img,
            "output": self.logits,
            "labels": self.labels,
        }

    @property
    def loss_dict(self) -> Dict[str, float]:
        """Return the loss dictionary."""
        res = defaultdict(float)
        if self._criterion_cls.loss_dict:
            res.update(
                {
                    "LOSS_CLASSIFIER": self._loss_cls.item(),
                    **self._criterion_cls.loss_dict,
                }
            )
        if self._scheduler_cls is not None:
            res["LR_CLS"] = self._opt_cls.param_groups[0]["lr"]
        if self.use_a3m:
            if self._criterion_a3m.loss_dict:
                res.update(
                    {
                        "LOSS_A3M": self._loss_a3m.item(),
                        **self._criterion_a3m.loss_dict,
                    }
                )
            if self._scheduler_a3m is not None:
                res["LR_A3M"] = self._opt_a3m.param_groups[0]["lr"]
        return res

    def train(self: T) -> T:
        """Set all modules to train mode."""
        self._train = True
        super().train(True)
        return self

    def eval(self: T) -> T:
        """Set all modules to eval mode."""
        self._train = False
        super().train(False)
        return self

    @property
    def device(self) -> torch.device:
        return self._device

    def to(self: T, device: torch.device) -> T:
        """Move all modules to the specified device."""
        self._device = device
        for key, val in self.tensors.items():
            if isinstance(val, list):
                self.tensors[key] = [v.to(device) for v in val]
            else:
                self.tensors[key] = val.to(device)
        self.net = self.net.to(device)
        self._criterion_cls = self._criterion_cls.to(device)
        if self.use_a3m:
            self._criterion_a3m = self._criterion_a3m.to(device)
        self.net.normalizer = self.net.normalizer.to(device)
        return self

    def load_state_dict(
        self: T,
        state_dict: Dict[str, Dict[str, Any]],
        strict: bool = True,
    ) -> T:
        """Load the state dictionary."""
        for key, val in self.net.named_modules_cls():
            val.load_state_dict(state_dict["net_cls"][key], strict)
        if self.use_a3m:
            for key, val in self.net.named_modules_a3m():
                val.load_state_dict(state_dict["net_a3m"][key], strict)
        for key, val in self.optimizers.items():
            val.load_state_dict(state_dict["opt"][key])
        return self

    def state_dict(
        self,
        destination: Optional[Dict[str, torch.Tensor]] = None,
        prefix: Optional[str] = None,
        keep_vars: bool = False,
    ) -> Dict[str, Optional[Dict[str, torch.Tensor]]]:
        """Return the state dictionary."""
        prefix = "" if prefix is None else prefix
        res = {}
        res["net_cls"] = {
            key: val.state_dict(
                destination=destination,  # type: ignore
                prefix=prefix,
                keep_vars=keep_vars,
            )
            for key, val in self.net.named_modules_cls()
        }
        if self.use_a3m:
            res["net_a3m"] = {
                key: val.state_dict(
                    destination=destination,  # type: ignore
                    prefix=prefix,
                    keep_vars=keep_vars,
                )
                for key, val in self.net.named_modules_a3m()
            }
        res["opt"] = {key: val.state_dict() for key, val in self.optimizers.items()}
        return res

    def set_input(self, data: torch.Tensor, labels: torch.Tensor) -> None:
        """Set the input tensors for the model the raw tensors have pixels
        values in rages [0, 1]."""
        # shape of data: (batch_size, C, H, W)
        check_tensor_range(data, (0, 1))
        self._n_batch = data.size(0)
        self.img = data.to(self._device, non_blocking=True)
        self.labels = labels.to(self._device, non_blocking=True)

    def forward(self, data: torch.Tensor) -> torch.Tensor:
        check_tensor_range(data, (0, 1))
        return self.net(data)

    def forward_viz(
        self,
        input: torch.Tensor,
        all_viz: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Dict[str, torch.Tensor]]]:
        check_tensor_range(input, (0, 1))
        _forward = cast(Callable, self.net.forward_with_viz)
        return _forward(input, all_viz=all_viz)

    def _forward_a3m(
        self,
        input: torch.Tensor,
        att: bool,
        viz: bool = False,
    ) -> Union[
        torch.Tensor,
        Tuple[torch.Tensor, Dict[str, Dict[str, torch.Tensor]]],
    ]:
        # initialize logits of shape (batch_size, C, H, W)
        B, C = self._n_batch, self.net.num_classes
        logits = torch.zeros(B, C, device=self._device)
        fdict = {}
        self.set_mask(att=att, amp=not att)
        if not viz:
            logits = self.forward(input)
        else:
            logits, _fdict = self.forward_viz(input, all_viz=True)
            for key, val in _fdict.items():
                if key not in fdict:
                    fdict[key] = {}
                for _key, _val in val.items():
                    fdict[key][_key] = _val
        return (logits, fdict) if viz else logits

    def forward_a3m(
        self,
        input: torch.Tensor,
        att: bool,
    ) -> torch.Tensor:
        _forward = cast(Callable, self._forward_a3m)
        return _forward(input, att=att, viz=False)

    def _compute_loss_cls(self) -> None:
        self._loss_cls = self._criterion_cls(
            logits=self.logits,
            logits_nat=self.logits_nat,
            labels=self.labels,
        )

    def _compute_loss_a3m(self) -> None:
        self._loss_a3m = self._criterion_a3m(
            logits_amp=self.logits_amp,
            logits_att=self.logits_att,
            logits_att_nat=self.logits_nat,
            labels=self.labels,
        )

    def set_mask(
        self,
        amp: bool = False,
        att: bool = False,
    ) -> None:
        return self.net.set_mask(amp=amp, att=att)

    def _train_cls_step(self, grad: bool = True) -> torch.Tensor:
        if self.use_a3m:
            self.set_mask(att=True)
            self.net.mode_stochastic = True  # stochastic training
        else:
            self.set_mask(amp=False, att=False)
        input = self.img
        if self.adversarial is not None:
            input = self.adversarial(input, self.labels)
        self.net.activate_cls(True)
        self.net.activate_a3m(True)
        self.logits_nat = torch.Tensor()
        if grad:
            self.logits = self.forward(input)
            # TRADES/MART training
            if self._criterion_cls.use_nat:
                self.logits_nat = self.forward(self.img)
        else:
            with torch.no_grad():
                self.logits = self.forward(input).detach()
        return input

    def train_cls_step(self) -> torch.Tensor:
        """Optimize each module sequentially. This represents one batch step."""
        input = self._train_cls_step(grad=True)
        self._opt_cls.zero_grad()
        self._compute_loss_cls()
        self._loss_cls.backward()
        self._opt_cls.step()
        return input

    def train_a3m_step(self, input: torch.Tensor) -> None:
        """Optimize each module sequentially. This represents one batch step."""
        # self._train_cls_step(grad=False)
        self.net.activate_cls(False)
        self.net.activate_a3m(True)
        self.net.mode_stochastic = True  # stochastic training
        self.logits_amp = self.forward_a3m(
            self.img,
            att=False,
        )
        self.logits_att = self.forward_a3m(
            input,
            att=True,
        )
        # TRADES/MART training
        self.logits_nat = torch.Tensor()
        if self._criterion_a3m.use_nat:
            self.logits_nat = self.forward_a3m(
                self.img,
                att=True,
            )
        self._opt_a3m.zero_grad()
        self._compute_loss_a3m()
        self._loss_a3m.backward()
        self._opt_a3m.step()

    def _train_cls_a3m_separate_step(self) -> None:
        input = self.train_cls_step()
        if not self.use_a3m:
            self.logits_amp = self.logits
            self.logits_att = self.logits
            return
        for _ in range(self._a3m.n_iter):
            self.train_a3m_step(input)

    def train_step(self) -> None:
        """Optimize each module sequentially. This represents one batch step."""
        self._train_cls_a3m_separate_step()

    def test_step(self, fast: bool = False) -> None:
        """Compute each module's loss value."""
        self.net.mode_stochastic = False  # deterministic inference

        if fast:
            self.logits_att = self.forward_a3m(self.img, att=True)
            self.logits_amp = self.logits_att
            self.logits = self.logits_att
            return

        # Traditional model
        self.set_mask(amp=False, att=False)
        self.logits = self.forward(self.img)
        # A3M model
        if not self.use_a3m:
            self.logits_amp = self.logits
            self.logits_att = self.logits
            return
        self.logits_amp = self.forward_a3m(self.img, att=False)
        self.logits_att = self.forward_a3m(self.img, att=True)

    def get_mask(self, input: torch.Tensor) -> torch.Tensor:
        _, fdict = self.forward_viz(input, all_viz=True)
        key = next(iter(fdict))
        return fdict[key]["mask"]

    @torch.no_grad()
    def visual_step(self) -> None:
        """Compute visual data."""
        self.logits = self.forward(self.img)
        if not self.use_a3m:
            self.logits_amp = self.logits
            self.logits_att = self.logits
            return
        self._feats_dict = defaultdict(dict)
        self._scalar_dict = defaultdict(dict)
        # Amplification mode
        self.set_mask(amp=True)
        self.logits_amp, dfeat_amp = self.forward_viz(self.img, all_viz=True)
        for lname, _dfeat_amp in dfeat_amp.items():
            self._feats_dict[lname].update(
                {
                    "amp_activation": _dfeat_amp["activation"],
                    "amp_pre_mask": _dfeat_amp["pre_mask"],
                    "amp_mask": _dfeat_amp["mask"],
                    "amp_act": _dfeat_amp["amp_act"],
                },
            )
            self._scalar_dict[lname].update(
                {
                    "amp_mask": _dfeat_amp["mask"].sum(dim=(1, 2, 3)),
                    "amp_alpha_m": _dfeat_amp["scalar_alpha_m"],
                    "amp_alpha_1m": _dfeat_amp["scalar_alpha_1m"],
                }
            )
        # Attenuation mode
        self.set_mask(att=True)
        self.logits_att, dfeat_att = self.forward_viz(self.img, all_viz=True)
        for lname, _dfeat_att in dfeat_att.items():
            self._feats_dict[lname].update(
                {
                    "att_activation": _dfeat_att["activation"],
                    "att_pre_mask": _dfeat_att["pre_mask"],
                    "att_mask": _dfeat_att["mask"],
                    "att_act": _dfeat_att["att_act"],
                },
            )
            self._scalar_dict[lname].update(
                {
                    "att_mask": _dfeat_att["mask"].sum(dim=(1, 2, 3)),
                    "att_alpha_m": _dfeat_att["scalar_alpha_m"],
                    "att_alpha_1m": _dfeat_att["scalar_alpha_1m"],
                }
            )

    def update_learning_rate(self) -> None:
        """Update the learning rate of the optimizer."""
        # TODO: make this more generic
        if not self._finetune_a3m or self._pretrain_cls:
            lr_cls_old = self._opt_cls.param_groups[0]["lr"]
            if isinstance(self._scheduler_cls, ReduceLROnPlateau):
                self._scheduler_cls.step(self._loss_cls)
            elif self._scheduler_cls is not None:
                self._scheduler_cls.step()
            lr_cls = self._opt_cls.param_groups[0]["lr"]
            if lr_cls_old != lr_cls:
                logger.info(
                    f"Update learning rate for cls: {lr_cls_old:.7f} -> {lr_cls:.7f}"
                )

        if not self.use_a3m:
            return

        lr_a3m_old = self._opt_a3m.param_groups[0]["lr"]
        if isinstance(self._scheduler_a3m, ReduceLROnPlateau):
            self._scheduler_a3m.step(self._loss_a3m)
        elif self._scheduler_a3m is not None:
            self._scheduler_a3m.step()
        lr_a3m = self._opt_a3m.param_groups[0]["lr"]
        if lr_a3m_old != lr_a3m:
            logger.info(
                f"Update learning rate for a3m: {lr_a3m_old:.7f} -> {lr_a3m:.7f}"
            )

    def get_intermediate_features(self) -> Dict[str, Dict[str, torch.Tensor]]:
        """Returns different intermediate features from the generator in a
        dictionary which takes the features names as key and the tensors as
        values."""
        return {
            id: {name: feats.detach() for name, feats in _feats_dict.items()}
            for id, _feats_dict in self._feats_dict.items()
        }

    def get_intermediate_scalars(self) -> Dict[str, Dict[str, torch.Tensor]]:
        return {
            id: {name: scalar.detach() for name, scalar in _scalar_dict.items()}
            for id, _scalar_dict in self._scalar_dict.items()
        }

    def get_intermediate_variables(self) -> Dict[str, List[Numeric]]:
        """Returns single intermediate variables from the generator which
        are used to sum two features maps together."""
        return self.net.get_intermediate_variables()
