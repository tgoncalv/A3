from typing import Tuple

import torch
import torch.nn.functional as F


def topk_pred(
    logits: torch.Tensor, labels: torch.Tensor, k: int = 1
) -> torch.Tensor:
    with torch.no_grad():
        _, idx = logits.topk(k, dim=1)
        correct = idx.eq(labels.view(-1, 1).expand_as(idx)).float()
    return correct


def ece_score(
    probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 15
) -> float:
    """
    Expected Calibration Error (ECE) with equal-width confidence bins.

    ECE = sum_b (|B_b|/N) * |acc(B_b) - conf(B_b)|
    where conf is max softmax probability.
    """
    conf, pred = probs.max(dim=1)  # [N], [N]
    correct = (pred == labels).float()  # [N]

    # Bin edges: (0,1]
    bin_edges = torch.linspace(0.0, 1.0, n_bins + 1, device=probs.device)

    ece = torch.zeros((), device=probs.device)
    # N = probs.size(0)

    for i in range(n_bins):
        lo = bin_edges[i]
        hi = bin_edges[i + 1]

        # (lo, hi]
        in_bin = (conf > lo) & (conf <= hi)
        if in_bin.any():
            prop = in_bin.float().mean()  # |B|/N
            acc_bin = correct[in_bin].mean()  # accuracy in bin
            conf_bin = conf[in_bin].mean()  # avg confidence in bin
            ece += prop * (acc_bin - conf_bin).abs()

    return ece.item()


def get_conf_stats(
    probs: torch.Tensor,
    labels: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # ) -> Tuple[torch.Tensor, int, torch.Tensor, int]:
    """
    Returns sums and counts of confidence split by correctness.

    confidence = max softmax probability
    correct if argmax == label

    Output:
      {
        "sum_conf_correct": float,
        "n_correct": int,
        "sum_conf_incorrect": float,
        "n_incorrect": int,
      }
    """
    conf, pred = probs.max(dim=1)  # [B]
    correct = pred == labels  # bool [B]

    # sum_conf_correct = conf[correct].sum().item()
    conf_correct = conf[correct]
    # n_correct = int(correct.sum().item())

    incorrect = ~correct
    # sum_conf_incorrect = conf[incorrect].sum().item()
    conf_incorrect = conf[incorrect]
    # n_incorrect = int(incorrect.sum().item())

    # return conf_correct, n_correct, conf_incorrect, n_incorrect
    return conf_correct, conf_incorrect
