import logging
from typing import Optional, Union

import torch
from torch import linalg as LA

logger = logging.getLogger("__name__")

SUPPORTED_PNORMS = ["inf", "1", "2"]
P_METHODS = ["smooth", "clamp", "mult"]


def check_p_norm(p_norm: Optional[Union[int, str]]) -> float:
    """Check if the p_norm is supported."""
    p_norm = "inf" if p_norm is None else str(p_norm).lower()
    if p_norm not in SUPPORTED_PNORMS:
        raise UnsupportedPNorm(p_norm)
    return float(p_norm)


class UnsupportedPNorm(NotImplementedError):
    def __init__(self, p_norm: str) -> None:
        super().__init__(
            f"p_norm {p_norm} is not implemented. Supported p_norms are"
            f" {SUPPORTED_PNORMS}"
        )


class Projector:
    def __init__(
        self,
        p_norm: Optional[Union[int, str]] = None,
        p_method: Optional[str] = None,
        eps: float = -1,
    ) -> None:
        """Class to project an input Tensor `x` to a constrained space defined
        by `eps` and `p_nrom`.

        Args:
            p_norm: p-Norm distance of the constrained space.
            p_method: Method to apply to respect the inf-norm (only applied when
                `p_norm` = "inf"). Either "smooth" (default) or "clamp". The
                former multiply the vector by `eps`, assuming that `x` is in
                [-1, 1]. The latter clamps all the values above `eps`.
            eps: Maeps value that the p-Nrom distance can reach.
        """
        p_norm = "inf" if p_norm is None else str(p_norm).lower()
        if p_norm not in SUPPORTED_PNORMS:
            raise UnsupportedPNorm(p_norm)
        self._p_norm = float(p_norm)
        self._p_method = "smooth" if p_method is None else p_method
        if self._p_method not in P_METHODS:
            raise NotImplementedError(self._p_method)
        self._eps = self.set_eps(eps)

    def set_eps(self, eps: float) -> Optional[float]:
        """Return the value of `eps`."""
        if eps > 0:
            if self._p_norm == float("inf"):
                if not isinstance(eps, int) or not 0 <= eps <= 255:
                    raise ValueError(
                        "eps must be an int in [0, 255] when p_norm=inf, "
                        f"got {eps}"
                    )
                return eps / 255
            else:
                if eps <= 1:
                    raise ValueError(
                        f"eps must be > 1 when p_norm=1 or 2, got {eps}"
                    )
                return eps
        return None

    @property
    def eps(self) -> float:
        """Return the value of `eps`."""
        return self._eps if self._eps is not None else 1

    def __call__(
        self,
        img_clean: torch.Tensor,
        img_pert: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the projection to the input Tensor `x`."""
        if self._eps is None:
            return img_pert

        # clamp projection
        if self._p_norm == float("inf") and self._p_method == "clamp":
            return torch.clamp(
                img_pert,
                min=img_clean - self._eps,
                max=img_clean + self._eps,
            )

        pert = img_pert - img_clean

        # multiplication projection
        if self._p_norm == float("inf") and self._p_method == "mult":
            pert = pert * self._eps

        # smooth projection
        else:
            x_norm = LA.norm(pert, ord=self._p_norm, dim=1, keepdim=True)
            tol = 1e-9  # avoid division by zero
            pert = pert * torch.clamp(self._eps / (x_norm + tol), max=1)

        return img_clean + pert
