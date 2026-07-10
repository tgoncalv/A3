from typing import Optional, Tuple

import torch


def check_tensor_range(
    x: torch.Tensor,
    range: Tuple[Optional[float], Optional[float]] = (0, 1),
) -> None:
    """Verify that `x` has values in the accepted `range`.

    Args:
        x: The tensor to check.
        range: Tuple of (min, max) values for the range. If `None`, the
            value is not checked.
    """
    # ignore if using mac (compatibility issue)
    if str(x.device).startswith("mps"):
        return
    auth_min, auth_max = range  # authorized min and max values
    x_min, x_max = x.min(), x.max()
    if (auth_min is not None and x_min < auth_min) or (
        auth_max is not None and x_max > auth_max
    ):
        raise ValueError(
            f"Tensor values should be in range [{auth_min}, {auth_max}]"
            f" but got [{x_min}, {x_max}]"
        )
