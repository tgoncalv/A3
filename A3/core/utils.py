import os
import random
import re
import subprocess
from typing import Any, List, Optional, Tuple, Union

import numpy as np

from .types import SingleIntArray
from .vars import PRETRAINED_FILENAMES


def get_existing_integers(
    path: str,
    regex_pattern: Optional[str] = None,
) -> SingleIntArray:
    """Get the integers found from `regex_pattern` inside `path`."""
    regex_pattern = (
        PRETRAINED_FILENAMES if regex_pattern is None else regex_pattern
    )
    integers = []
    for file_name in os.listdir(path):
        # Check if file name matches the required pattern using regex
        match = re.match(regex_pattern, file_name)
        if match:
            integers.append(int(match.group(1)))
    return np.sort(integers)


def random_sample(arr: List, n: int) -> Union[Any, Tuple]:
    """Sample `n` independent items from `arr`. This function doesn't use
    `random.seed` because its algorithms doesn't work with a seed."""
    if n <= 0:
        raise ValueError("'n' should be a strictly positive integer")
    if n > len(arr):
        raise ValueError(
            f"'n' is longer than the array's length ({n} vs {len(arr)})"
        )
    random.shuffle(arr)
    return tuple(arr[:n]) if n > 1 else arr[0]


def get_git_commit_id() -> str:
    """Get the current git commit hash (short or long)."""

    try:
        commit_id = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode("utf-8")
            .strip()
        )

    except Exception:
        commit_id = "no-git"

    return commit_id
