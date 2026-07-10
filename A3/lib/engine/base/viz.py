import os
from typing import Dict

import torch
from tqdm import tqdm

from A3.core.types import ArgsDict
from A3.lib.framework import ClassifierFramework
from A3.lib.model.attacks import AttacksDict
from A3.lib.utils.sampler import sample_images


def _save_feats(
    images: torch.Tensor,
    labels: torch.Tensor,
    feats: Dict[str, Dict[str, torch.Tensor]],
    dir: str,
    epoch: int,
    save_img: bool = False,
    sample_level: int = 0,
):
    if save_img:
        sample_images(
            img_batch=images,
            img_dir=dir,
            img_name="input",
            epoch=epoch,
            split_batch=True,
        )
    for layer_id, layer_feats in tqdm(feats.items(), desc=f"Save viz to {dir}"):
        layer_dir = os.path.join(dir, layer_id)

        def _dir(name: str) -> str:
            return os.path.join(layer_dir, name)

        # get feature size using the first element
        B, _, _, _ = next(iter(layer_feats.values())).shape
        for i_batch in range(B):
            common_args = {
                "img_name": f"batch_{i_batch}",
                "epoch": epoch,
                "to_heatmap": True,
            }
            img_labels = []
            img_compact = []
            ##############
            # Activation #
            ##############
            if sample_level > 1 and "activation" in layer_feats:
                _img = layer_feats["activation"][i_batch]
                sample_images(_img, _dir("activation"), **common_args)
                img_labels.append("activation")
                img_compact.append(_img.mean(dim=0))
                if "mask" in layer_feats:
                    #####################
                    # Masked activation #
                    #####################
                    _img = layer_feats["activation"][i_batch] * layer_feats[
                        "mask"
                    ][i_batch].unsqueeze(-1).unsqueeze(-1)
                    sample_images(_img, _dir("activation_m"), **common_args)
                    img_labels.append("activation_m")
                    img_compact.append(_img.mean(dim=0))
                    _img = layer_feats["activation"][i_batch] * (
                        1
                        - layer_feats["mask"][i_batch]
                        .unsqueeze(-1)
                        .unsqueeze(-1)
                    )
                    sample_images(_img, _dir("activation_1m"), **common_args)
                    img_labels.append("activation_1m")
                    img_compact.append(_img.mean(dim=0))
            ############
            # pre_mask #
            ############
            if sample_level > 4 and "pre_mask" in layer_feats:
                _img = layer_feats["pre_mask"][i_batch]
                sample_images(_img, _dir("pre_mask"), **common_args)
                img_labels.append("pre_mask")
                img_compact.append(_img.mean(dim=0))
            ########
            # mask #
            ########
            if sample_level > 4 and "mask" in layer_feats:
                _img = layer_feats["mask"][i_batch]
                sample_images(_img, _dir("mask"), **common_args)
                img_labels.append("mask")
                img_compact.append(_img.mean(dim=0))
            ###########
            # amp act #
            ###########
            if sample_level > 1 and "amp_act" in layer_feats:
                ################
                # Original amp #
                ################
                _img = layer_feats["amp_act"][i_batch]
                sample_images(_img, _dir("amp"), **common_args)
                img_labels.append("amp")
                img_compact.append(_img.mean(dim=0))
                ###############
                # Heatmap amp #
                ###############
                _img = (
                    layer_feats["amp_act"][i_batch]
                    - layer_feats["activation"][i_batch]
                ).abs()
                sample_images(_img, _dir("heat_amp"), **common_args)
                img_labels.append("heat_amp")
                img_compact.append(_img.mean(dim=0))
                ##############
                # Masked amp #
                ##############
                _img = layer_feats["amp_act"][i_batch] * layer_feats["mask"][
                    i_batch
                ].unsqueeze(-1).unsqueeze(-1)
                sample_images(_img, _dir("amp_m"), **common_args)
                img_labels.append("amp_m")
                img_compact.append(_img.mean(dim=0))
                _img = layer_feats["amp_act"][i_batch] * (
                    1 - layer_feats["mask"][i_batch].unsqueeze(-1).unsqueeze(-1)
                )
                sample_images(_img, _dir("amp_1m"), **common_args)
                img_labels.append("amp_1m")
                img_compact.append(_img.mean(dim=0))
            ###########
            # att act #
            ###########
            if sample_level > 1 and "att_act" in layer_feats:
                ################
                # Original att #
                ################
                _img = layer_feats["att_act"][i_batch]
                sample_images(_img, _dir("att"), **common_args)
                img_labels.append("att")
                img_compact.append(_img.mean(dim=0))
                ###############
                # Heatmap att #
                ###############
                _img = (
                    layer_feats["att_act"][i_batch]
                    - layer_feats["activation"][i_batch]
                ).abs()
                sample_images(_img, _dir("heat_att"), **common_args)
                img_labels.append("heat_att")
                img_compact.append(_img.mean(dim=0))
                ##############
                # Masked att #
                ##############
                _img = layer_feats["att_act"][i_batch] * layer_feats["mask"][
                    i_batch
                ].unsqueeze(-1).unsqueeze(-1)
                sample_images(_img, _dir("att_m"), **common_args)
                img_labels.append("att_m")
                img_compact.append(_img.mean(dim=0))
                _img = layer_feats["att_act"][i_batch] * (
                    1 - layer_feats["mask"][i_batch].unsqueeze(-1).unsqueeze(-1)
                )
                sample_images(_img, _dir("att_1m"), **common_args)
                img_labels.append("att_1m")
                img_compact.append(_img.mean(dim=0))
            ##########################
            # combine compact images #
            ##########################
            sample_images(
                img_batch=torch.stack(img_compact, dim=0),
                img_dir=layer_dir,
                img_name=f"batch_{i_batch}",
                epoch=epoch,
                labels=img_labels,
            )


def sample_one_batch(
    images: torch.Tensor,
    labels: torch.Tensor,
    model: ClassifierFramework,
    args: ArgsDict,
    attackers: AttacksDict = {},
    sample_first: bool = False,
):
    epoch = args.current_epoch
    model.eval()
    model.net.mode_stochastic = False
    device = model.device
    images = images.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)

    def _save_nat_adv_viz(input: torch.Tensor, folder_suffix: str):
        _fdicts = {"nat": model.forward_viz(input, all_viz=True)[1]}
        _save_feats(
            images=input,
            labels=labels,
            feats=_fdicts["nat"],
            dir=os.path.join(args.img_dir, f"nat_{folder_suffix}"),
            epoch=epoch,
            save_img=sample_first,
            sample_level=args.sample_level,
        )
        if model.adversarial is not None:
            input = model.adversarial(input, labels)
            _fdicts["adv"] = model.forward_viz(input, all_viz=True)[1]
            _save_feats(
                images=input,
                labels=labels,
                feats=_fdicts["adv"],
                dir=os.path.join(args.img_dir, f"adv_{folder_suffix}"),
                epoch=epoch,
                save_img=sample_first,
                sample_level=args.sample_level,
            )
        # save_plots(
        #     feats=_fdicts,
        #     dir=os.path.join(args.img_dir, f"plots_{folder_suffix}"),
        #     epoch=epoch,
        # )

    # vanilla model
    model.set_mask(att=False, amp=False)
    _save_nat_adv_viz(images, "")
    # attenuation / amplification
    model.set_mask(att=True)
    _save_nat_adv_viz(images, "att")
    model.set_mask(amp=True)
    _save_nat_adv_viz(images, "amp")

