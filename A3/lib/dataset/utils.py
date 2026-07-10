import logging
import random
from typing import Dict, List, Tuple

from tqdm import tqdm

logger = logging.getLogger("__name__")


def split_ids_filenames(
    ids_filenames: Dict[str, List[str]],
    max_img: int = -1,
) -> Tuple[List[int], List[str]]:
    pairs = [
        (int(idx), filename)
        for idx, filenames in tqdm(ids_filenames.items())
        for filename in filenames
    ]
    if not pairs:
        return [], []

    if max_img == -1 or max_img >= len(pairs):
        random.shuffle(pairs)
    else:
        pairs = random.sample(pairs, max_img)

    idx_list, filenames_list = zip(*pairs)
    return list(idx_list), list(filenames_list)


def get_samples(
    filenames: Dict[str, List[str]],
    desired_classes: Dict[str, List[int]],
) -> Tuple[List[int], List[str]]:
    desired_keys, desired_vals = [], []
    for key, vals in desired_classes.items():
        for val in vals:
            desired_keys.append(int(key))
            desired_vals.append(filenames[key][val])
    return desired_keys, desired_vals
