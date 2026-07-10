import logging
from typing import Dict, Tuple

import torch
from torch.nn import functional as F

logger = logging.getLogger("__name__")


def act_prenorm_relu(x: torch.Tensor) -> torch.Tensor:
    """Activation function before normalization."""
    mu = x.mean(dim=(2, 3), keepdim=True)
    sigma = x.std(dim=(2, 3), keepdim=True) + 1e-8
    return F.relu((x - mu) / sigma)


def act_prenorm_abs(x: torch.Tensor) -> torch.Tensor:
    """Activation function before normalization."""
    mu = x.mean(dim=(2, 3), keepdim=True)
    sigma = x.std(dim=(2, 3), keepdim=True) + 1e-8
    return torch.abs((x - mu) / sigma)


class A3M:
    def __init__(
        self,
        version: int = 3,
        n_iter: int = 1,
        tau: float = 0.1,
        hard: bool = True,
        revert_mask: bool = False,
        gamma: float = 1.0,
        act: str = "relu",
        apply_mean: str = "sum",
        binary_mask: bool = False,
        random_mask: bool = False,
        amp_scale: float = 1.0,
        att_scale: float = 1.0,
    ) -> None:
        """
        Activation Amplification and Attenuation Module (A3M)
        """
        self._version = version
        self.n_iter = n_iter
        self.tau = tau
        self.hard = hard
        self.revert_mask = revert_mask
        self.gamma = gamma
        self.apply_mean = apply_mean
        self.binary_mask = binary_mask
        self.random_mask = random_mask
        self.amp_scale = amp_scale
        self.att_scale = att_scale
        act = act.lower()
        if act == "relu":
            self.act = F.relu
        elif act == "abs":
            self.act = torch.abs
        elif act == "none":
            self.act = lambda x: x
        elif act == "prenorm_relu":
            self.act = act_prenorm_relu
        elif act == "prenorm_abs":
            self.act = act_prenorm_abs
        else:
            raise ValueError(f"Activation '{act}' not found.")

        logger.info(
            f"Initialized A3M with {version=}, {tau=}, {hard=}, "
            f"{revert_mask=}, "
            f"{gamma=}, {act=}, {apply_mean=}"
        )

    @staticmethod
    def gumbel_noise(x: torch.Tensor, is_eval: bool = False) -> torch.Tensor:
        """
        Sample Gumbel noise for a given tensor.

        Args:
            tensor (torch.Tensor): Input tensor to match the shape.
            is_eval (bool): Whether to sample noise or not.

        Returns:
            torch.Tensor: Gumbel noise of the same shape as input tensor.
        """
        if is_eval:
            return torch.zeros_like(x)  # make it deterministic
        return -torch.log(-torch.log(torch.rand_like(x) + 1e-8) + 1e-8)

    def gumbel_mask(
        self,
        x_mask: torch.Tensor,
        is_eval: bool = False,
        force_hard: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute the gumbel-softmax mask from the input tensor."""
        _shape = x_mask.shape
        if self.binary_mask:
            # binary mask
            if self.revert_mask:
                mask = (x_mask < 0).float()
            else:
                mask = (x_mask > 0).float()
            mask.requires_grad = True
            return mask, mask
        if self.random_mask:
            # random mask
            mask = torch.randint(
                low=0,
                high=2,
                size=_shape,
                device=x_mask.device,
                dtype=x_mask.dtype,
            )
            mask.requires_grad = True
            return mask, mask
        # Normalize to [0, 1]
        x_mask = torch.sigmoid(x_mask)
        # (B x C) -> (B x 1 x C)
        x_mask = x_mask.reshape(x_mask.shape[0], 1, -1)
        # Compute log probabilities
        log_x = torch.log(x_mask + 1e-8)
        log_1_x = torch.log(1 - x_mask + 1e-8)
        # Compute the gumbel noise
        noise_x = self.gumbel_noise(x_mask, is_eval)
        noise_1_x = self.gumbel_noise(x_mask, is_eval)
        # Compute logits with temperature scaling
        logits = torch.cat(
            [
                (log_x + noise_x) / self.tau,
                (log_1_x + noise_1_x) / self.tau,
            ],
            dim=1,
        )
        # Compute the gumbel softmax
        mask = torch.softmax(logits, dim=1)
        softmask = mask
        if self.hard or force_hard:
            # perform the trick to get the hard version
            _index = torch.argmax(mask, dim=1, keepdim=True)
            hardmask = torch.zeros_like(mask).scatter_(1, _index, 1).detach()
            mask = hardmask + (mask - mask.detach())
        # mask[:, 0] is the mask for positive x (log_x)
        # mask[:, 1] is the mask for negative x (log_1_x)
        _id = 0 if self.revert_mask else 1
        return mask[:, _id].view(_shape), softmask[:, _id].view(_shape)

    def __call__(
        self,
        x: torch.Tensor,
        x_avg: torch.Tensor,
        x_mask: torch.Tensor,
        alpha: torch.Tensor,
        is_eval: bool = False,
        suppress: bool = False,
        suppress_all_m: bool = False,
        suppress_all_1m: bool = False,
        return_dict: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        _dict = {}
        mask, softmask = self.gumbel_mask(
            x_mask=x_mask,
            is_eval=is_eval,
            force_hard=False,
        )
        if return_dict:
            _dict["mask"] = mask
            _dict["softmask"] = softmask
            _dict["scalar_alpha_m"] = torch.tensor(0.0).view(1)
            _dict["scalar_alpha_1m"] = torch.tensor(0.0).view(1)
            _dict["scalar_s1"] = torch.tensor(0.0).view(1)
            _dict["scalar_s2"] = torch.tensor(0.0).view(1)
        # B x C -> B x C x 1 x 1
        mask = mask.view(x.shape[0], x.shape[1], 1, 1)
        if suppress and suppress_all_m:
            x = x * (1 - mask)
        elif suppress and suppress_all_1m:
            x = x * mask
        else:
            if self.apply_mean == "mean":
                s1 = self.act(x_avg).mean(dim=(1, 2, 3))
                s2 = self.act(x_avg * mask).mean(dim=(1, 2, 3))
            elif self.apply_mean == "sum":
                s1 = self.act(x_avg).sum(dim=(1, 2, 3))
                s2 = self.act(x_avg * mask).sum(dim=(1, 2, 3))
            elif self.apply_mean == "mean_HW":
                s1 = self.act(x_avg).mean(dim=(2, 3)).sum(dim=1)
                s2 = self.act(x_avg * mask).mean(dim=(2, 3)).sum(dim=1)
            elif self.apply_mean == "mean_nonzero":
                nonzero = (
                    torch.count_nonzero(self.act(x_avg), dim=(1, 2, 3))
                    + 1e-8
                )
                s1 = self.act(x_avg).sum(dim=(1, 2, 3)) / nonzero
                s2 = self.act(x_avg * mask).sum(dim=(1, 2, 3)) / nonzero
            else:
                raise ValueError(
                    f"Mean method '{self.apply_mean}' not found."
                )
            alpha = alpha.abs()
            s1, s2 = s1 * alpha, s2 * alpha
            _dict["scalar_s1"] = s1
            _dict["scalar_s2"] = s2
            if self._version == 0:
                fm = torch.log1p(s2) / (torch.log1p(s1) + 1e-8) ** self.gamma
                f1m = 1 - fm
                fm, f1m = fm.view(-1, 1, 1, 1), f1m.view(-1, 1, 1, 1)
                _mult = -1 if suppress else 1
                if not suppress and self.amp_scale != 1:
                    _mult *= self.amp_scale
                if suppress and self.att_scale != 1:
                    _mult *= self.att_scale
                x = x * (1 + _mult * (fm * mask + f1m * (1 - mask)))
                if return_dict:
                    _dict["scalar_alpha_m"] = fm.view(-1)
                    _dict["scalar_alpha_1m"] = f1m.view(-1)
            else:
                raise ValueError(f"Alpha version {self._version} not found.")
        return x, _dict
