import logging
import os
import random
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch
from torch.utils.tensorboard.writer import SummaryWriter

from A3.core.args import (
    set_data_args,
    set_env_args,
    set_loss_args,
    set_model_args,
    set_optimizer_args,
    set_output_args,
    set_preload_args,
)
from A3.core.setup import (
    check_weights_preload,
    merge_args_yaml,
    save_args,
    set_device,
    set_imgs_dir,
    set_logger,
    set_output,
    set_seed,
    set_stamp,
    set_tensorboard_dir,
)
from A3.core.types import ArgsDict, DataLoader, Parser
from A3.lib.dataset import load_metaloader
from A3.lib.dataset.loader import MetaLoader
from A3.lib.framework import ClassifierFramework, load_custom_model
from A3.lib.model.attacks import AttacksDict, load_attackers

logger = logging.getLogger("__name__")


@dataclass
class RunContext:
    args: ArgsDict
    metaloader: MetaLoader
    model: ClassifierFramework
    attackers: AttacksDict
    model_name: str
    start_epoch: int
    acc_mean: float
    test_loader: DataLoader
    fixed_images: torch.Tensor
    fixed_labels: torch.Tensor
    train_loader: Optional[DataLoader] = None
    writer: Optional[SummaryWriter] = None

    @property
    def required_train_loader(self) -> DataLoader:
        if self.train_loader is None:
            raise RuntimeError("This run context was created for inference.")
        return self.train_loader


def load_args() -> ArgsDict:
    """Load CLI arguments and merge them with the selected yaml file."""
    parser = Parser()
    for add_args in (
        set_env_args,
        set_output_args,
        set_model_args,
        set_optimizer_args,
        set_loss_args,
        set_data_args,
        set_preload_args,
    ):
        add_args(parser)
    return merge_args_yaml(parser.parse_args())


def prepare_run(args: ArgsDict, prefix: str) -> ArgsDict:
    """Prepare logging, random state, device, output folders, and cfg export."""
    args.training = prefix == "train"
    set_logger(level=args.logging, save_dir=args.logger_dir, debug=args.debug)
    args.seed = set_seed(args.seed)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    args.device = set_device(args.seed)
    args.stamp_list = set_stamp(args, prefix=prefix)
    args.output = set_output(args)
    if args.training:
        args.tensorboard_dir = set_tensorboard_dir(args)
    args.img_dir = set_imgs_dir(args)

    check_weights_preload(args.resume_path, args.resume_epoch)
    save_args(args)
    return args


def create_writer(args: ArgsDict) -> SummaryWriter:
    if args.pretrain_cls:
        return SummaryWriter(
            os.path.join(args.tensorboard_dir, args.pretrain_weight)
        )
    return SummaryWriter(args.tensorboard_dir)


def load_context(args: ArgsDict, writer: Optional[SummaryWriter] = None) -> RunContext:
    """Build the dataset, model, attackers, checkpoint state, and viz batch."""
    start_epoch = args.resume_epoch
    metaloader = load_metaloader(args)

    model = ClassifierFramework().setup(metaloader, args).to(args.device)
    attackers = load_attackers(args, model.net, True)
    if args.adversarial_training is not None:
        model.set_adversarial(args, attackers)

    model_name = model.classifier_name
    acc_mean = 0.0
    if not args.pretrain_cls:
        model_name = f"{args.model_name}_{args.model_subname}_{model_name}"
    if start_epoch != 0 and args.resume_path is not None:
        start_epoch, acc_mean, model = load_custom_model(
            args.resume_path,
            model_name,
            start_epoch,
            model=model,
        )
    start_epoch = max(0, start_epoch)
    args.current_epoch = start_epoch

    fixed_images, fixed_labels = metaloader.get_viz_data(args.viz_dict)
    return RunContext(
        args=args,
        metaloader=metaloader,
        model=model,
        attackers=attackers,
        model_name=model_name,
        start_epoch=start_epoch,
        acc_mean=acc_mean,
        train_loader=metaloader.dataloader("train") if args.training else None,
        test_loader=metaloader.dataloader("test"),
        fixed_images=fixed_images,
        fixed_labels=fixed_labels,
        writer=writer,
    )


def log_metrics(
    logger_text: str,
    metrics: dict,
    epoch: int,
    writer: Optional[SummaryWriter] = None,
    tag_prefix: Optional[str] = None,
) -> None:
    """Send metrics to TensorBoard when available and always log one line."""
    for key, val in metrics.items():
        if writer is not None and tag_prefix is not None:
            writer.add_scalar(f"{tag_prefix} {key}", val, epoch)
        logger_text += f", {key}: {val}"
    logger.info(logger_text)


def choose_train_step(args: ArgsDict) -> Callable:
    from A3.lib.engine.base import finetune_a3m, pretrain_cls, train

    if args.pretrain_cls:
        return pretrain_cls
    if args.finetune_a3m:
        return finetune_a3m
    return train
