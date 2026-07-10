import os
from typing import List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from .images import (
    add_title,
    get_title_font_size,
    label_conf,
    make_grid,
    tensor_to_np_img,
    tensor_to_pil,
)


def sample_images(
    img_batch: torch.Tensor,
    img_dir: str,
    img_name: str,
    epoch: int,
    target_labels: Optional[List[Tuple[str, float]]] = None,
    old_labels: Optional[List[Tuple[str, float]]] = None,
    labels: Optional[Union[List[str], List[Tuple[str, float]]]] = None,
    title: Optional[str] = None,
    skip_unlabeled: bool = False,
    to_heatmap: bool = False,
    split_batch: bool = False,
    n_col_per_row: Optional[List[int]] = None,
) -> None:
    """Save images from torch image batch.

    Args:
        img_batch: Batch of images to save.
        img_dir: Saving directory.
        img_name: Name of the image.
        epoch: corresponding epoch of the batch.
        label: Label of the perturbation target.
        labels: Optionally specify the label of the images to add as a title
            to the grid image. Each label should be either a string or a list
            of string. The latter allows to write the original and perturbed
            label name.
        title: Global title to give to the grid image.
        n_col: Number of column in the grid image.
        skip_unlabeled: If True, skip the images that have no label.
    """
    if len(img_batch) > 16 and split_batch and n_col_per_row is None:
        for i in range(0, len(img_batch), 16):
            _target_labels = (
                target_labels[i : i + 16] if target_labels is not None else None
            )
            sample_images(
                img_batch[i : i + 16],
                img_dir,
                f"{img_name}_part{i}",
                epoch,
                _target_labels,
                old_labels[i : i + 16] if old_labels is not None else None,
                labels[i : i + 16] if labels is not None else None,
                title,
                skip_unlabeled,
                to_heatmap,
            )
    os.makedirs(img_dir, exist_ok=True)
    imgs = [
        tensor_to_pil(
            img,
            normalize=True,
            norm_range=(0, 1),
            to_heatmap=to_heatmap,
        )
        for img in img_batch.cpu()
    ]
    grid_image = make_grid(imgs, n_col_per_row=n_col_per_row)
    full_img_name = f"epoch_{epoch:04d}_{img_name}.png"

    if not skip_unlabeled:
        grid_image.save(os.path.join(img_dir, full_img_name))

    if title is None and labels is None:
        return

    def _add_title(grid_image: Image.Image, title: str) -> Image.Image:
        font = get_title_font_size(grid_image, title, rate_h=0.7, rate_w=0.8)
        return add_title(grid_image, title, font_size=font)

    if not skip_unlabeled:
        img_dir = os.path.join(img_dir, "label")
    os.makedirs(img_dir, exist_ok=True)
    if title is not None and not skip_unlabeled:
        grid_image = _add_title(grid_image, title)
        grid_image.save(os.path.join(img_dir, full_img_name))

    if labels is None:
        return

    if len(labels) != len(imgs):
        raise ValueError(
            "The number of images and its corresponding labels are different"
            f" ({len(imgs)} != {len(labels)})."
        )

    font = min(
        [
            get_title_font_size(img, label_conf(label))
            for img, label in zip(imgs, labels)
        ]
    )

    imgs = [
        add_title(
            img,
            label,
            None if old_labels is None else old_labels[i],
            None if target_labels is None else target_labels[i],
            font_size=font,
        )
        for i, (img, label) in enumerate(zip(imgs, labels))
    ]

    grid_image = make_grid(imgs, n_col_per_row=n_col_per_row)
    if title is not None:
        grid_image = _add_title(grid_image, title)
    grid_image.save(os.path.join(img_dir, full_img_name))


def image_statistics(
    img: torch.Tensor,
    img_dir: str,
    img_name: str,
    epoch: int,
    title: str,
    img_title: Optional[str] = None,
    img_title_color: Optional[str] = None,
) -> None:
    """Save statistical data about a torch image.

    Args:
        img: The image to analyze.
        img_dir: Saving directory.
        img_name: Name of the image.
        epoch: corresponding epoch of the batch.
        title: Global title to give to the grid image.
        img_title: Title for the image.
        img_title_color: Color for the image's title.
    """
    os.makedirs(img_dir, exist_ok=True)
    img_title_color = "black" if img_title_color is None else img_title_color
    img_arr = tensor_to_np_img(img.cpu(), normalize=True, range=(0, 1))

    fig = plt.figure(layout="constrained", figsize=(20, 8))
    subfigs = fig.subfigures(1, 2, wspace=0.07)

    subfigs[0].set_facecolor("0.75")
    axs_left = subfigs[0].subplots(1, 1)
    if img_title is not None:
        subfigs[0].suptitle(
            img_title, fontsize="x-large", color=img_title_color
        )
    axs_left.imshow(img_arr)
    plt.grid(False)

    subfigs[1].set_facecolor("0.85")
    axs_right = subfigs[1].subplots(3, 1, sharex=True)
    for i, ax in enumerate(axs_right):
        pixels = img_arr[i].flatten()
        mean, std = np.mean(pixels), np.std(pixels)
        hist, bins = np.histogram(pixels, bins=256, range=(0, 255))
        cent_bins = (bins[:-1] + bins[1:]) / 2
        cnt_nor = hist / len(pixels)
        width = np.diff(bins)
        ax.bar(cent_bins, cnt_nor, width=width, color="green")
        ax.set_ylabel("Pixels (ratio)")
        ax.set_title(f"Channel {i}")
        ax.axvline(mean, color="red", linewidth=1, label="mean")
        ax.axvspan(
            max(0, mean - std),
            min(255, mean + std),
            alpha=0.1,
            color="cyan",
            edgecolor=None,
            label="std",
        )
        ax.legend()

    fig.suptitle(title, fontsize="xx-large")
    full_img_name = f"epoch_{epoch:04d}_{img_name}.png"
    plt.savefig(os.path.join(img_dir, full_img_name))
    plt.close()
