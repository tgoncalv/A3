import math
from typing import List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

TEXT_FONT = "Gidole-Regular.ttf"
BORDER_H_RATE = 0.11


def label_conf(input: Union[str, Tuple[str, float]]) -> str:
    if not isinstance(input, tuple):
        return input
    return f"{input[0]} ({input[1]:.2f})"


def tensor_to_np_img(
    img: torch.Tensor,
    normalize: bool = False,
    range: Tuple[int, int] = (0, 1),
) -> npt.NDArray[np.int_]:
    """Transform a tensor to a numpy image with a potential normalization.

    Returns:
        A numpy array with int values between 0 and 255.
    """
    if normalize:
        # low, high = range
        # img = (torch.clamp(img, low, high) - low) / max(high - low, 1e-5)
        low, high = float(img.min()), float(img.max())
        img = (img - low) / (high - low + 1e-5)
    arr = torch.clamp(img * 255 + 0.5, 0, 255).byte().numpy()
    if len(arr.shape) < 3:
        arr = arr[None, ...]
    arr = arr.transpose(1, 2, 0)
    if arr.shape[2] > 3:
        arr = np.abs(arr).mean(axis=2, keepdims=True)
    if arr.shape[2] == 1:
        # apply colormap
        cmap = plt.get_cmap("viridis")
        arr = (arr.squeeze() - arr.min()) / max(arr.max() - arr.min(), 1e-5)
        arr = (cmap(arr) * 255).astype(np.uint8)
    elif arr.shape[2] == 3:
        pass
    else:
        raise ValueError(f"Invalid shape: {arr.shape}")
    return arr


def tensor_to_pil(
    img: torch.Tensor,
    normalize: bool = False,
    norm_range: Tuple[int, int] = (0, 1),
    min_size: Tuple[int, int] = (100, 100),
    to_heatmap: bool = False,
) -> Image.Image:
    """Transform a tensor to a PIL Image with a potential normalization.

    Args:
        img: Image to transform.
        normalize: Whether to normalize the image.
        range: If normalize is `True`, the range of the image.
        min_size: Minimum size of the image in the form `(width, height)`.
    """
    res = Image.fromarray(tensor_to_np_img(img, normalize, norm_range))
    if to_heatmap:
        res = res.convert("L")  # convert to grayscale
        cmap = plt.get_cmap("coolwarm")
        res = Image.fromarray((cmap(np.array(res)) * 255).astype(np.uint8))
    width, height = res.size
    width = max(width, min_size[0])
    height = max(height, min_size[1])
    return res.resize((width, height))


def get_title_font_size(
    img: Image.Image,
    title: Union[str, List[str]],
    rate_h: float = 1,
    rate_w: float = 1,
) -> int:
    """Get the font size of the text to put as a title on top of the image.
    A white rectangle is created on top of the image with a height proportional
    to the original images' height. Consequently, the font size of the title
    also needs to be proportional, hence this function.

    Args:
        img: Concerned image.
        title: The full title of the image.
        rate_h: Percentage between 0 and 1 to tell how high the text should be
            compared to the height of the white rectangle.
        rate_w: Percentage between 0 and 1 to tell how wide the text should be
            compared to the width of the white rectangle.
    """
    rate_h = 1 if not 0 < rate_h <= 1 else rate_h
    rate_w = 1 if not 0 < rate_w <= 1 else rate_w

    img_w, img_h = img.size
    border_h = int(BORDER_H_RATE * img_h)

    title = [title] if isinstance(title, str) else title
    full_text = " -> ".join(title)
    font_size = 2
    font = ImageFont.truetype(TEXT_FONT, size=font_size)
    left, top, right, bottom = font.getbbox(full_text)
    text_w, text_h = right - left, bottom - top
    while text_h < rate_h * border_h and text_w < rate_w * img_w:
        font_size += 2
        font = ImageFont.truetype(TEXT_FONT, size=font_size)
        left, top, right, bottom = font.getbbox(full_text)
        text_w, text_h = right - left, bottom - top
    font_size -= 2

    return font_size


def add_title(
    img: Image.Image,
    label: Union[str, Tuple[str, float]],
    old_label: Optional[Union[str, Tuple[str, float]]] = None,
    target_label: Optional[Union[str, Tuple[str, float]]] = None,
    font_size: int = 10,
) -> Image.Image:
    """Add a title to the PIL image `img`. The label could be a single string
    or a list of string. If it's a list of string, The title would be in the
    form 'label[0] -> label[1] -> ...`. The first string would be in black and
    the others would be black if the string is the same as `label[0]` otherwise
    red. Additionally, if `target_label` is specified, all the strings in
    `label` would be appear in blue if they match with the `target_label`."""
    img_w, img_h = img.size
    border_h = int(BORDER_H_RATE * img_h)

    img = ImageOps.expand(img, border=(1, border_h, 1, 1), fill="white")

    font = ImageFont.truetype(TEXT_FONT, size=font_size)
    left, top, right, bottom = font.getbbox(label_conf(label))
    text_w, text_h = right - left, bottom - top

    x, y = (img_w // 2 - text_w // 2, border_h // 2 - text_h // 2)

    draw = ImageDraw.Draw(img)
    label_name = label if isinstance(label, str) else label[0]
    old_label_name, target_label_name = None, None
    if old_label is not None:
        old_label_name = (
            old_label if isinstance(old_label, str) else old_label[0]
        )
    if target_label is not None:
        target_label_name = (
            target_label if isinstance(target_label, str) else target_label[0]
        )
    color = "black"
    if target_label is not None and label_name == target_label_name:
        color = "blue"
    elif old_label is not None and label_name != old_label_name:
        color = "red"
    draw.text(
        (x, y),
        text=label_conf(label),
        font=font,
        fill=color,
        align="center",
    )

    return img


def make_grid(
    imgs: List[Image.Image],
    n_col: Optional[int] = None,
    n_col_per_row: Optional[List[int]] = None,
) -> Image.Image:
    """Create a grid image containing all the images in `imgs`.

    Args:
        imgs: The list of images to merge into a single one.
        n_col: Number of columns in the grid.
    """
    if n_col_per_row is not None:
        n_row = len(n_col_per_row)
        n_col = max(n_col_per_row)
    elif n_col is None:
        n_row = int(math.sqrt(len(imgs)))
        n_col = -(-len(imgs) // n_row)
    else:
        n_row = -(-len(imgs) // n_col)
    width = max(img.width for img in imgs)
    height = max(img.height for img in imgs)

    grid_img = Image.new("RGB", (n_col * width, n_row * height))
    if n_col_per_row is None:
        for i, img in enumerate(imgs):
            row_idx = i // n_col
            col_idx = i % n_col
            grid_img.paste(img, (col_idx * width, row_idx * height))
    else:
        for row_idx, n_col_row in enumerate(n_col_per_row):
            for col_idx in range(n_col_row):
                img_idx = sum(n_col_per_row[:row_idx]) + col_idx
                grid_img.paste(
                    imgs[img_idx], (col_idx * width, row_idx * height)
                )

    return grid_img
