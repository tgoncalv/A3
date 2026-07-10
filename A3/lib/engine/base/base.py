import json
import logging
import os
from collections import defaultdict
from typing import DefaultDict, Dict, Optional

import torch
from torch.utils.tensorboard.writer import SummaryWriter
from tqdm import tqdm

from A3.core.types import ArgsDict, DataLoader, Numeric
from A3.lib.framework import ClassifierFramework
from A3.lib.model.attacks import AttacksDict
from A3.lib.utils.metric import ece_score, get_conf_stats, topk_pred

logger = logging.getLogger("__name__")


def pretrain_cls(
    dataloader: DataLoader,
    model: ClassifierFramework,
    args: ArgsDict,
    writer: Optional[SummaryWriter] = None,
) -> Dict[str, Numeric]:
    model = model.train()
    model.net.mode_stochastic = True
    accs = defaultdict(float)
    losses: DefaultDict[str, Numeric] = defaultdict(float)
    all_stats = {}
    pbar = tqdm(total=1 if args.debug else len(dataloader))
    n_samples = 0
    for idx, (imgs, labels, filenames) in enumerate(dataloader):
        # prepare data in the model
        imgs = imgs.to(model.device, non_blocking=True)
        labels = labels.to(model.device, non_blocking=True)
        model.set_input(data=imgs, labels=labels)
        # perform one step of training
        model.train_cls_step()

        # store loss values
        for key, val in model.loss_dict.items():
            losses[key] += val

        # compute accuracies
        batch_size = len(labels)
        accs["acc_natural"] += topk_pred(model.logits, labels, k=1).sum().item()

        # store stats for analysis
        if args.save_all_stats:
            pass

        # update loop information
        pbar.update(1)
        n_samples += batch_size
        pbar.set_description(
            f"Training Epoch [{args.current_epoch}/{args.max_epoch}]"
            f", L: {losses['LOSS_CLASSIFIER'] / n_samples:.4E}"
            f", AC: {accs['acc_natural'] / n_samples * 100:.2f}%"
            f", AC3: {accs['acc_3'] / n_samples * 100:.2f}%"
        )
        pbar.set_postfix()

        if args.debug:
            break

    for key, val in accs.items():
        accs[key] = val / n_samples
    # save stats for analysis
    if args.save_all_stats:
        path = os.path.join(args.output, "filenames", "stats")
        filename = f"epoch_{args.current_epoch}.json"
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, filename), mode="w") as f:
            json.dump(all_stats, f)
    pbar.close()
    return {**losses, **accs}


def finetune_a3m(
    dataloader: DataLoader,
    model: ClassifierFramework,
    args: ArgsDict,
    writer: Optional[SummaryWriter] = None,
) -> Dict[str, Numeric]:
    model = model.train()
    model.net.mode_stochastic = True
    accs = defaultdict(float)
    losses: DefaultDict[str, Numeric] = defaultdict(float)
    all_stats = {}
    pbar = tqdm(total=1 if args.debug else len(dataloader))
    n_samples = 0
    for idx, (imgs, labels, filenames) in enumerate(dataloader):
        # prepare data in the model
        imgs = imgs.to(model.device, non_blocking=True)
        labels = labels.to(model.device, non_blocking=True)
        model.set_input(data=imgs, labels=labels)
        # perform one step of training
        model.train_a3m_step(imgs)

        # store loss values
        for key, val in model.loss_dict.items():
            losses[key] += val

        # compute accuracies
        accs["acc_amp"] += topk_pred(model.logits_amp, labels, k=1).sum().item()
        accs["acc_att"] += topk_pred(model.logits_att, labels, k=1).sum().item()

        # store stats for analysis
        if args.save_all_stats:
            pass

        # update loop information
        pbar.update(1)
        n_samples += len(labels)  # batch_size
        pbar.set_description(
            f"Training Epoch [{args.current_epoch}/{args.max_epoch}]"
            f", L_A3M: {losses['LOSS_A3M'] / n_samples:.4E}"
            f", AC_AMP: {accs['acc_amp'] / n_samples * 100:.2f}%"
            f", AC_ATT: {accs['acc_att'] / n_samples * 100:.2f}%"
        )
        pbar.set_postfix()

        if args.debug:
            break

    for key, val in accs.items():
        accs[key] = val / n_samples
    # save stats for analysis
    if args.save_all_stats:
        all_stats["variables"] = model.get_intermediate_variables()
        all_stats["meta"] = {"A3M": model.a3m_configs}
        path = os.path.join(args.output, "filenames", "stats")
        filename = f"epoch_{args.current_epoch}.json"
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, filename), mode="w") as f:
            json.dump(all_stats, f)
    pbar.close()
    return {**losses, **accs}


def train(
    dataloader: DataLoader,
    model: ClassifierFramework,
    args: ArgsDict,
    writer: Optional[SummaryWriter] = None,
) -> Dict[str, Numeric]:
    model = model.train()
    model.net.mode_stochastic = True
    accs = defaultdict(float)
    losses: DefaultDict[str, Numeric] = defaultdict(float)
    all_stats = {}
    pbar = tqdm(total=1 if args.debug else len(dataloader))
    n_samples = 0
    for idx, (imgs, labels, filenames) in enumerate(dataloader):
        # prepare data in the model
        imgs = imgs.to(model.device, non_blocking=True)
        labels = labels.to(model.device, non_blocking=True)
        model.set_input(data=imgs, labels=labels)
        # perform one step of training
        model.train_step()

        # store loss values
        for key, val in model.loss_dict.items():
            losses[key] += val

        # compute accuracies
        accs["acc_natural"] += topk_pred(model.logits, labels, k=1).sum().item()
        accs["acc_amp"] += topk_pred(model.logits_amp, labels, k=1).sum().item()
        accs["acc_att"] += topk_pred(model.logits_att, labels, k=1).sum().item()

        # store stats for analysis
        if args.save_all_stats:
            pass

        # update loop information
        pbar.update(1)
        n_samples += len(labels)  # batch_size
        pbar.set_description(
            f"Training Epoch [{args.current_epoch}/{args.max_epoch}]"
            f", L: {losses['LOSS_CLASSIFIER'] / n_samples:.4E}"
            f", L_A3M: {losses['LOSS_A3M'] / n_samples:.4E}"
            f", AC: {accs['acc_natural'] / n_samples * 100:.2f}%"
            f", AC_AMP: {accs['acc_amp'] / n_samples * 100:.2f}%"
            f", AC_ATT: {accs['acc_att'] / n_samples * 100:.2f}%"
        )
        pbar.set_postfix()

        if args.debug:
            break

    for key, val in accs.items():
        accs[key] = val / n_samples
    # save stats for analysis
    if args.save_all_stats:
        all_stats["variables"] = model.get_intermediate_variables()
        all_stats["meta"] = {"A3M": model.a3m_configs}
        path = os.path.join(args.output, "filenames", "stats")
        filename = f"epoch_{args.current_epoch}.json"
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, filename), mode="w") as f:
            json.dump(all_stats, f)
    pbar.close()
    return {**losses, **accs}


def test(
    dataloader: DataLoader,
    model: ClassifierFramework,
    args: ArgsDict,
    attackers: AttacksDict = {},
    writer: Optional[SummaryWriter] = None,
    fast: bool = False,
) -> Dict[str, Numeric]:
    epoch = args.current_epoch
    test_one_batch = args.debug or epoch % args.test_interval != 0
    model = model.eval()
    model.net.mode_stochastic = False
    accs, acc_mean = defaultdict(float), 0
    ensemble_list = [n.lower() for n in args.ensemble_eval]
    losses: DefaultDict[str, Numeric] = defaultdict(float)
    all_stats = {}
    pbar = tqdm(total=1 if args.debug else len(dataloader))
    n_samples = 0
    mask_stats = defaultdict(float)
    conf_stats = defaultdict(float)
    conf_stats_full = defaultdict(list)
    _mask_clean: torch.Tensor
    for idx, (imgs, labels, filenames) in enumerate(dataloader):
        # prepare data in the model
        imgs = imgs.to(model.device, non_blocking=True)
        labels = labels.to(model.device, non_blocking=True)
        model.set_input(data=imgs, labels=labels)
        # perform one step of testing
        with torch.no_grad():
            # _, logits_supp_m, logits_supp_1m = model.test_step(fast=fast)
            model.test_step(fast=fast)
        ensemble_preds = defaultdict(list)

        # compute accuracies
        _acc = topk_pred(model.logits, labels, k=1)
        accs["acc_natural"] += _acc.sum().item()
        if "clean" in ensemble_list:
            ensemble_preds["ens_vanilla"].append(_acc)
        _acc = topk_pred(model.logits_att, labels, k=1)
        accs["acc_att"] += _acc.sum().item()
        acc_mean += _acc.sum().item() / (1 + len(attackers))
        if args.conf_stats:
            probs = model.logits_att.softmax(dim=1)
            conf_stats["conf_natural"] += probs.max(dim=1).values.sum().item()
            conf_stats["ece_natural"] += ece_score(probs, labels)
            (
                conf_correct,
                conf_incorrect,
            ) = get_conf_stats(probs, labels)
            conf_stats["conf_correct_natural"] += conf_correct.sum().item()
            conf_stats["n_correct_natural"] += len(conf_correct)
            conf_stats["conf_incorrect_natural"] += conf_incorrect.sum().item()
            conf_stats["n_incorrect_natural"] += len(conf_incorrect)
            if args.conf_stats_full:
                conf_stats_full["conf_natural"].extend(
                    probs.max(dim=1).values.cpu().tolist()
                )
                conf_stats_full["conf_correct_natural"].extend(
                    conf_correct.cpu().tolist()
                )
                conf_stats_full["conf_incorrect_natural"].extend(
                    conf_incorrect.cpu().tolist()
                )
        if "clean" in ensemble_list:
            ensemble_preds["ens_att"].append(_acc)
        if not fast:
            _acc = topk_pred(model.logits_amp, labels, k=1)
            accs["acc_amp"] += _acc.sum().item()
            if "clean" in ensemble_list:
                ensemble_preds["ens_amp"].append(_acc)
            if args.conf_stats:
                probs = model.logits_amp.softmax(dim=1)
                conf_stats["conf_natamp"] += (
                    probs.max(dim=1).values.sum().item()
                )
                conf_stats["ece_natamp"] += ece_score(probs, labels)
                (
                    conf_correct,
                    conf_incorrect,
                ) = get_conf_stats(probs, labels)
                conf_stats["conf_correct_natamp"] += conf_correct.sum().item()
                conf_stats["n_correct_natamp"] += len(conf_correct)
                conf_stats[
                    "conf_incorrect_natamp"
                ] += conf_incorrect.sum().item()
                conf_stats["n_incorrect_natamp"] += len(conf_incorrect)
                if args.conf_stats_full:
                    conf_stats_full["conf_natamp"].extend(
                        probs.max(dim=1).values.cpu().tolist()
                    )
                    conf_stats_full["conf_correct_natamp"].extend(
                        conf_correct.cpu().tolist()
                    )
                    conf_stats_full["conf_incorrect_natamp"].extend(
                        conf_incorrect.cpu().tolist()
                    )
        if args.mask_stats:
            _mask_clean = model.get_mask(imgs) > 0.5

        # compute accuracies with adversarial attacks
        model.net.mode_stochastic = False
        for attack_name, attack in attackers.items():
            # Attenuation mode
            model.set_mask(att=True)
            imgs_pert = attack(imgs=imgs, labels=labels)
            with torch.no_grad():
                _pred = model(imgs_pert)
                if args.mask_stats:
                    _mask_att = model.get_mask(imgs_pert) > 0.5
                    mask_stats[f"hamming_{attack_name}"] += (
                        (_mask_clean == _mask_att)
                        .float()
                        .mean(dim=1)
                        .sum()
                        .item()
                    )
                    inter = (_mask_clean & _mask_att).float().sum(dim=1)
                    union = (_mask_clean | _mask_att).float().sum(dim=1)
                    mask_stats[f"iou_{attack_name}"] += (
                        torch.where(
                            union > 0, inter / union, torch.ones_like(union)
                        )
                        .sum()
                        .item()
                    )
            _acc = topk_pred(_pred, labels, k=1)
            accs[f"acc_{attack_name}_att"] += _acc.sum().item()
            if args.conf_stats:
                probs = _pred.softmax(dim=1)
                conf_stats[f"conf_{attack_name}_att"] += (
                    probs.max(dim=1).values.sum().item()
                )
                conf_stats[f"ece_{attack_name}_att"] += ece_score(probs, labels)
                (
                    conf_correct,
                    conf_incorrect,
                ) = get_conf_stats(probs, labels)
                conf_stats[
                    f"conf_correct_{attack_name}_att"
                ] += conf_correct.sum().item()
                conf_stats[f"n_correct_{attack_name}_att"] += len(conf_correct)
                conf_stats[
                    f"conf_incorrect_{attack_name}_att"
                ] += conf_incorrect.sum().item()
                conf_stats[f"n_incorrect_{attack_name}_att"] += len(
                    conf_incorrect
                )
                if args.conf_stats_full:
                    conf_stats_full[f"conf_{attack_name}_att"].extend(
                        probs.max(dim=1).values.cpu().tolist()
                    )
                    conf_stats_full[f"conf_correct_{attack_name}_att"].extend(
                        conf_correct.cpu().tolist()
                    )
                    conf_stats_full[f"conf_incorrect_{attack_name}_att"].extend(
                        conf_incorrect.cpu().tolist()
                    )
            if attack_name.lower().split("_")[0] in ensemble_list:
                ensemble_preds["ens_att"].append(_acc)
            acc_mean += _acc.sum().item() / (1 + len(attackers))
            if not fast:
                # Vanilla model
                model.set_mask(amp=False, att=False)
                imgs_pert = attack(imgs=imgs, labels=labels)
                with torch.no_grad():
                    _pred = model(imgs_pert)
                _acc = topk_pred(_pred, labels, k=1)
                accs[f"acc_{attack_name}"] += _acc.sum().item()
                if attack_name.lower().split("_")[0] in ensemble_list:
                    ensemble_preds["ens_vanilla"].append(_acc)
                # Amplification mode
                model.set_mask(amp=True)
                imgs_pert = attack(imgs=imgs, labels=labels)
                with torch.no_grad():
                    _pred = model(imgs_pert)
                _acc = topk_pred(_pred, labels, k=1)
                accs[f"acc_{attack_name}_amp"] += _acc.sum().item()
                if attack_name.lower().split("_")[0] in ensemble_list:
                    ensemble_preds["ens_amp"].append(_acc)
                if args.conf_stats:
                    probs = _pred.softmax(dim=1)
                    conf_stats[f"conf_{attack_name}_amp"] += (
                        probs.max(dim=1).values.sum().item()
                    )
                    conf_stats[f"ece_{attack_name}_amp"] += ece_score(
                        probs, labels
                    )
                    (
                        conf_correct,
                        conf_incorrect,
                    ) = get_conf_stats(probs, labels)
                    conf_stats[
                        f"conf_correct_{attack_name}_amp"
                    ] += conf_correct.sum().item()
                    conf_stats[f"n_correct_{attack_name}_amp"] += len(
                        conf_correct
                    )
                    conf_stats[
                        f"conf_incorrect_{attack_name}_amp"
                    ] += conf_incorrect.sum().item()
                    conf_stats[f"n_incorrect_{attack_name}_amp"] += len(
                        conf_incorrect
                    )
                    if args.conf_stats_full:
                        conf_stats_full[f"conf_{attack_name}_amp"].extend(
                            probs.max(dim=1).values.cpu().tolist()
                        )
                        conf_stats_full[
                            f"conf_correct_{attack_name}_amp"
                        ].extend(conf_correct.cpu().tolist())
                        conf_stats_full[
                            f"conf_incorrect_{attack_name}_amp"
                        ].extend(conf_incorrect.cpu().tolist())

        # compute ensemble accuracies
        for mode, preds in ensemble_preds.items():
            if len(preds) == 0:
                continue
            # all preds should be `1` to be counted as correct
            _acc = torch.stack(preds, dim=0).all(dim=0).sum().item()
            accs[mode] += _acc

        # store stats for analysis
        if args.save_all_stats:
            pass

        # update loop information
        pbar.update(1)
        n_samples += len(labels)  # batch_size
        if fast:
            _txt = f"Evaluating Epoch [{epoch}/{args.max_epoch}]"
            for attack_name in attackers.keys():
                _txt += (
                    f", {attack_name}:"
                    f" {accs[f'acc_{attack_name}_att'] / n_samples * 100:.2f}%"
                )
            pbar.set_description(_txt)
        else:
            pbar.set_description(
                f"Evaluating Epoch [{epoch}/{args.max_epoch}]"
                # f", L: {losses['LOSS_CLASSIFIER'] / n_samples:.4E}"
                # f", L_A3M: {losses['LOSS_A3M'] / n_samples:.4E}"
                f", AC: {accs['acc_natural'] / n_samples * 100:.2f}%"
                f", AC_AMP: {accs['acc_amp'] / n_samples * 100:.2f}%"
                f", AC_ATT: {accs['acc_att'] / n_samples * 100:.2f}%"
                f", AC_M: {acc_mean / n_samples * 100:.2f}%"
            )
        pbar.set_postfix()

        if test_one_batch:
            break

    for key, val in accs.items():
        accs[key] = val / n_samples
    for key, val in mask_stats.items():
        mask_stats[key] = val / n_samples
        if key.startswith("n_"):
            pass
        elif "correct" in key or "incorrect" in key:
            key_n = key.replace("conf_", "n_")
            if conf_stats[key_n] > 0:
                conf_stats[key] = val / conf_stats[key_n]
        else:
            conf_stats[key] = val / n_samples
    accs["acc_mean"] = acc_mean / n_samples
    # save stats for analysis
    if args.save_all_stats:
        all_stats["variables"] = model.get_intermediate_variables()
        all_stats["meta"] = {"A3M": model.a3m_configs}
        path = os.path.join(args.output, "filenames", "stats", "test")
        filename = f"epoch_{args.current_epoch}.json"
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, filename), mode="w") as f:
            json.dump(all_stats, f)
    if args.conf_stats and args.conf_stats_full:
        path = os.path.join(args.output, "conf_stats", "test")
        filename = f"epoch_{args.current_epoch}.json"
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, filename), mode="w") as f:
            json.dump(conf_stats_full, f)
    pbar.close()
    return {**losses, **accs, **mask_stats, **conf_stats}
