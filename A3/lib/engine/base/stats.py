import os
from collections import defaultdict
from typing import Dict, List

import torch
from tqdm import tqdm

from A3.core.types import ArgsDict, DataLoader
from A3.lib.framework import ClassifierFramework
from A3.lib.utils.plots import plot_histograms


def get_stats(
    dataloader: DataLoader, model: ClassifierFramework, args: ArgsDict
):
    epoch = args.current_epoch
    test_one_batch = args.debug or epoch % args.test_interval != 0
    model = model.eval()
    model.net.mode_stochastic = False

    def _add_stats(
        stats: Dict[str, Dict[str, Dict[str, List[torch.Tensor]]]],
        imgs: torch.Tensor,
        labels: torch.Tensor,
    ):
        _preds: Dict[str, torch.Tensor] = {}
        _fdicts: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {}
        _preds["nat"], _fdicts["nat"] = model.forward_viz(imgs, all_viz=True)
        if model.adversarial is not None:
            imgs = model.adversarial(imgs, labels)
            _preds["adv"], _fdicts["adv"] = model.forward_viz(
                imgs, all_viz=True
            )
        for key, value in _preds.items():
            _preds[key] = torch.argmax(value, dim=1).detach().cpu()
        labels = labels.detach().cpu()
        # list of input names (usually only "nat" and/or "adv")
        inames = list(_fdicts.keys())
        # list of layers (e.g.: "conv1", "conv2", "fc1", etc.)
        lnames = list(_fdicts[inames[0]].keys())
        # list of feature names (e.g.: "activation", "mask", "amp_act", etc.)
        fnames = list(_fdicts[inames[0]][lnames[0]].keys())
        for lname in lnames:
            if lname not in stats:
                stats[lname] = {}
            for fname in fnames:
                if fname not in [
                    "activation",
                    "amp_act",
                    "att_act",
                    "mask",
                    "softmask",
                    "scalar_alpha_m",
                    "scalar_alpha_1m",
                    "scalar_s1",
                    "scalar_s2",
                ]:
                    continue
                B = _fdicts[inames[0]][lname][fname].shape[0]
                if fname not in stats[lname]:
                    stats[lname][fname] = {}
                    if B == labels.shape[0]:
                        stats[lname][f"{fname}_succ"] = {}
                        stats[lname][f"{fname}_fail"] = {}
                for iname in inames:
                    if iname not in stats[lname][fname]:
                        stats[lname][fname][iname] = []
                        if B == labels.shape[0]:
                            stats[lname][f"{fname}_succ"][iname] = []
                            stats[lname][f"{fname}_fail"][iname] = []
                    # append the feature to the list
                    stats[lname][fname][iname].append(
                        _fdicts[iname][lname][fname]
                        .view(B, -1)
                        .mean(dim=1)
                        .detach()
                        .cpu()
                    )
                    if B == labels.shape[0]:
                        stats[lname][f"{fname}_succ"][iname].append(
                            _fdicts[iname][lname][fname]
                            .view(B, -1)
                            .mean(dim=1)[labels == _preds[iname]]
                            .detach()
                            .cpu()
                        )
                        stats[lname][f"{fname}_fail"][iname].append(
                            _fdicts[iname][lname][fname]
                            .view(B, -1)
                            .mean(dim=1)[labels != _preds[iname]]
                            .detach()
                            .cpu()
                        )
                if (
                    fname in ["amp_act", "att_act"]
                    and "mask" in fnames
                    and "activation" in fnames
                ):
                    for fextra, mask in [
                        (f"mask_{fname}_m", _fdicts[iname][lname]["mask"]),
                        (f"mask_{fname}_1m", 1 - _fdicts[iname][lname]["mask"]),
                    ]:
                        for iname in inames:
                            if fextra not in stats[lname]:
                                stats[lname][fextra] = {}
                                if B == labels.shape[0]:
                                    stats[lname][f"{fextra}_succ"] = {}
                                    stats[lname][f"{fextra}_fail"] = {}
                            if iname not in stats[lname][fextra]:
                                stats[lname][fextra][iname] = []
                                if B == labels.shape[0]:
                                    stats[lname][f"{fextra}_succ"][iname] = []
                                    stats[lname][f"{fextra}_fail"][iname] = []
                            if f"{iname}_mod" not in stats[lname][fextra]:
                                stats[lname][fextra][f"{iname}_mod"] = []
                                if B == labels.shape[0]:
                                    # fmt: off
                                    stats[lname][f"{fextra}_succ"][f"{iname}_mod"] = []  # noqa
                                    stats[lname][f"{fextra}_fail"][f"{iname}_mod"] = []  # noqa
                                    # fmt: on
                            stats[lname][fextra][f"{iname}_mod"].append(
                                (
                                    _fdicts[iname][lname][fname]
                                    * mask.unsqueeze(-1).unsqueeze(-1)
                                )
                                .view(B, -1)
                                .mean(dim=1)
                                .detach()
                                .cpu()
                            )
                            if B == labels.shape[0]:
                                stats[lname][f"{fextra}_succ"][
                                    f"{iname}_mod"
                                ].append(
                                    (
                                        _fdicts[iname][lname][fname]
                                        * mask.unsqueeze(-1).unsqueeze(-1)
                                    )
                                    .view(B, -1)
                                    .mean(dim=1)[labels == _preds[iname]]
                                    .detach()
                                    .cpu()
                                )
                                stats[lname][f"{fextra}_fail"][
                                    f"{iname}_mod"
                                ].append(
                                    (
                                        _fdicts[iname][lname][fname]
                                        * mask.unsqueeze(-1).unsqueeze(-1)
                                    )
                                    .view(B, -1)
                                    .mean(dim=1)[labels != _preds[iname]]
                                    .detach()
                                    .cpu()
                                )
                            stats[lname][fextra][iname].append(
                                (
                                    _fdicts[iname][lname]["activation"]
                                    * mask.unsqueeze(-1).unsqueeze(-1)
                                )
                                .view(B, -1)
                                .mean(dim=1)
                                .detach()
                                .cpu()
                            )
                            if B == labels.shape[0]:
                                stats[lname][f"{fextra}_succ"][
                                    f"{iname}"
                                ].append(
                                    (
                                        _fdicts[iname][lname]["activation"]
                                        * mask.unsqueeze(-1).unsqueeze(-1)
                                    )
                                    .view(B, -1)
                                    .mean(dim=1)[labels == _preds[iname]]
                                    .detach()
                                    .cpu()
                                )
                                stats[lname][f"{fextra}_fail"][
                                    f"{iname}"
                                ].append(
                                    (
                                        _fdicts[iname][lname]["activation"]
                                        * mask.unsqueeze(-1).unsqueeze(-1)
                                    )
                                    .view(B, -1)
                                    .mean(dim=1)[labels != _preds[iname]]
                                    .detach()
                                    .cpu()
                                )

        # _save_plots(
        #     feats=_fdicts,
        #     dir=os.path.join(args.img_dir, f"plots_{folder_suffix}"),
        #     epoch=epoch,
        # )

    all_stats = defaultdict(dict)
    for idx, (imgs, labels, filenames) in tqdm(
        enumerate(dataloader),
        desc="Stats",
        total=1 if test_one_batch else len(dataloader),
    ):
        imgs = imgs.to(model.device, non_blocking=True)
        labels = labels.to(model.device, non_blocking=True)
        # vanilla model
        _add_stats(all_stats[""], imgs, labels)
        if model.use_a3m:
            model.set_mask(amp=True)
            _add_stats(all_stats["amp"], imgs, labels)
            model.set_mask(att=True)
            _add_stats(all_stats["att"], imgs, labels)
        if test_one_batch:
            break
    # save stats
    for mode, stats in all_stats.items():
        for layer_name, layer_feats in stats.items():
            for fname, feats in layer_feats.items():
                for iname, feat_list in feats.items():
                    feats[iname] = torch.cat(feat_list).numpy()
                save_path = os.path.join(
                    args.img_dir,
                    f"plots_{epoch}",
                    f"plots_{mode}",
                    layer_name,
                )
                if not os.path.exists(save_path):
                    os.makedirs(save_path, exist_ok=True)
                plot_histograms(
                    xs=feats,
                    save_path=os.path.join(save_path, f"{fname}.pdf"),
                )
