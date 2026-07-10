import logging
import os
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa
from scipy.stats import gaussian_kde

# Activate the SciencePlots style
plt.style.use(["science", "ieee", "no-latex"])

logger = logging.getLogger("__name__")


def plot_scalars(
    xs: List[np.ndarray],
    ys: List[np.ndarray],
    save_path: str,
    legend: Optional[List[str]] = None,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    grid: bool = True,
) -> None:
    """Plot a scalar graph."""
    fig, ax = plt.subplots(figsize=(8, 5))
    markers = ["o", "s", "x", "D", "^", "v", "<", ">", "P", "*"]
    for i, (x, y) in enumerate(zip(xs, ys)):
        ax.plot(x, y, marker=markers[i], markersize=4)
    if legend:
        ax.legend(legend)
    if title:
        ax.set_title(title, fontsize=14)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=12)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=12)
    if grid:
        ax.grid(True, linestyle="--", linewidth=0.5)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_histograms(
    xs: Dict[str, np.ndarray],
    save_path: str,
    bins: int = 50,
    alpha: float = 0.65,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))

    tab_colors = plt.get_cmap("tab10").colors  # type: ignore
    keys = list(xs.keys())

    # --- Compute global min and max ---
    all_values = np.concatenate([xs[k].flatten() for k in keys])
    global_min = np.min(all_values)
    global_max = np.max(all_values)
    x_values = np.linspace(global_min, global_max, 1000)

    for idx, key in enumerate(keys):
        values = xs[key].flatten()
        if len(values) == 0:
            logger.warning(
                f"No data for key: {key} in save path: {save_path}, skipping."
            )
            continue
        color = tab_colors[idx % len(tab_colors)]

        mean = np.mean(values)
        std = np.std(values)
        min_v, max_v = np.min(values), np.max(values)
        median = np.median(values)
        q1, q3 = np.percentile(values, [25, 75])

        label = (
            f"{key}:\n"
            fr"$\mu$={mean:.2f}, $\sigma$={std:.2f}\n"
            f"min={min_v:.2f}, max={max_v:.2f}\n"
            f"med={median:.2f}, Q1={q1:.2f}, Q3={q3:.2f}"
        )

        ax.hist(
            values,
            bins=bins,
            range=(global_min, global_max),
            density=True,
            alpha=alpha,
            label=label,
            color=color,
            linewidth=0,
        )
        kde = gaussian_kde(values)
        ax.plot(
            x_values,
            kde(x_values),
            color=color,
            linewidth=2.5,
            linestyle="-",
            alpha=1.0,
            label=None,
        )

    ax.set_xlabel("Value", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.grid(True, linestyle="--", alpha=0.6)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300)

    # save with legend

    save_path_legend = os.path.join(
        os.path.dirname(save_path), "legend", os.path.basename(save_path)
    )
    os.makedirs(os.path.dirname(save_path_legend), exist_ok=True)
    legend = ax.legend(loc="upper right", fontsize=9, frameon=True)
    legend.get_frame().set_edgecolor("gray")
    legend.get_frame().set_linewidth(0.8)

    fig.tight_layout()
    fig.savefig(save_path_legend, dpi=300)
    plt.close(fig)
