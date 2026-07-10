import datetime
import logging
import os
from typing import List, Optional, Tuple

import numpy as np
from addict import Dict as addict
from numpy import random
from ruamel.yaml import YAML
from torchvision import torch

from .args import DEFAULT_ARGS
from .types import ArgsDict
from .utils import get_existing_integers, get_git_commit_id

logger = logging.getLogger("__name__")


def set_logger(
    level: Optional[str] = None,
    save_dir: Optional[str] = None,
    debug: bool = False,
) -> Tuple[str, str]:
    """Setup the logging system.

    Args:
        level: Logging level. Default is "WARNING".
        save_dir: Path to the logger folder. Default is "logger/".
        debug: If True, add a prefix to the log file directory.
    """
    # set logger level
    level = "WARNING" if level is None else level
    logger.setLevel(logging.getLevelName(level))

    # set logger saving path
    save_dir = "logger" if save_dir is None else save_dir
    save_dir = os.path.join("debug" if debug else "", save_dir)
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
    save_dir = os.path.join(save_dir, f"logger_{timestamp}.log")
    logger.addHandler(logging.FileHandler(save_dir))

    logger.info(f"Set logger level to {level}")
    logger.info(f"Save logs into {save_dir} folder")

    return level, save_dir


def load_yaml(file_path: str) -> addict:
    """Load all the parameters from yaml file.

    Args:
        - file_path: Path to the yaml file.

    Note: Returns an empty dictionary if the yaml file doesn't exist.
    """
    if file_path is None or not os.path.isfile(file_path):
        logger.info(f"yaml path {file_path} doesn't exist.")
        return addict()
    logger.info(f"Loading args from yaml path: {file_path}")
    with open(file_path, "r") as f:
        yaml = YAML(typ='safe')
        yaml_args = yaml.load(f)
    return addict(yaml_args)


def merge_args_yaml(args) -> addict:
    """Merge python script's default arguments with the configurations
    written in a yaml file.

    Args:
        args: The default arguments. This should also contain the path to the
            yaml file.

    Note: Returns `args` if the yaml file doesn't exist.
    """
    yaml_args = dict(load_yaml(args.yaml))
    curr_args = dict(vars(args))
    curr_args.update(
        {
            k: v
            for k, v in yaml_args.items()
            if k not in curr_args
            or curr_args[k] is None
            or (curr_args[k] == DEFAULT_ARGS[k] and k != "dataset")
        }
    )
    curr_args.update(
        {k: None for k, v in curr_args.items() if v == "NO_DEFAULT"}
    )
    return addict(curr_args)


def set_seed(seed: Optional[int] = None) -> int:
    """Set the seed for all the modules.

    Args:
        seed: Value of the seed. Set a random seed if equals to `None`.

    Return:
        The value of the seed.
    """
    if seed is None:
        seed = random.randint(0, 1000000000)
        logger.info(f"No seed specified. The default seed is set to {seed}")
    else:
        logger.info(f"Using seed {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return seed


def set_device(seed: int) -> torch.device:
    """Set the device to use (CPU or GPU (cuda, mps, ...)).

    Args:
        seed: The random seed to set to cuda is GPU is available.

    Note: The GPU ids selection isn't handled here because it can be easily
        restricted by calling python in the following way:
        `CUDA_VISIBLE_DEVICE=<gpu_ids> python3 -m ...`.
    """
    if torch.backends.mps.is_available():  # pyright: ignore
        return torch.device("mps")
    if not torch.cuda.is_available():
        return torch.device("cpu")
    logger.info(f"Found {torch.cuda.device_count()} CUDA devices")
    torch.cuda.manual_seed_all(seed)
    return torch.device("cuda")


def set_stamp(
    args: ArgsDict, prefix: Optional[str] = None, suffix: Optional[str] = None
) -> List[str]:
    """Create the reference name of the running experiment.

    Args:
        args: Full config of the script on which this function would base on to
            generate a unique and comprehensive name.
        prefix: String that would appear at the beginning of the name.
        suffix: String that would appear at the end of the name.
    """
    timestamp = datetime.datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
    stamp = [
        args.model_name,
        f"{args.model_subname}_{get_git_commit_id()}",
        timestamp,
    ]
    stamp = [prefix, *stamp] if prefix is not None else stamp
    stamp = [*stamp, suffix] if suffix is not None else stamp
    stamp = ["debug", *stamp] if args.debug else stamp
    logger.info(f"Create reference name: {'_'.join(stamp)}")
    return stamp


def set_output(args: ArgsDict) -> str:
    """Set the output directory path.

    Args:
        args: Full config of the script on which this function would base on to
            generate the output directory.
    """
    output = os.path.join(args.output, *args.stamp_list)
    os.makedirs(output, exist_ok=True)
    logger.addHandler(logging.FileHandler(os.path.join(output, "logger.log")))
    logger.info(f"All the output will be saved into {output}")
    return output


def set_tensorboard_dir(args: ArgsDict) -> str:
    """Set the tensorboard directory path.

    Args:
        args: Full config of the script on which this function would base on to
            generate the tensorboard directory.
    """
    output = args.tensorboard_dir
    output = os.path.join(
        output,
        args.model_name,
        args.dataset,
        args.base_classifier,
        f"{args.model_subname}_{get_git_commit_id()}",
    )
    os.makedirs(output, exist_ok=True)
    logger.info(f"Set tensorboard's directory to {output}")
    return output


def set_imgs_dir(args: ArgsDict) -> str:
    """Set the images path.

    Args:
        args: Full config of the script on which this function would base on to
            generate the directory.
    """
    imgs_dir = os.path.join(args.output, "images")
    os.makedirs(imgs_dir, exist_ok=True)
    return imgs_dir


def check_weights_preload(
    resume_path: Optional[str],
    resume_epoch: int,
    regex_pattern: Optional[str] = None,
) -> bool:
    """Check that the weights' preloading parameters are logical.

    Args:
        resume_path: The default directory where the weights are located.
        resume_epoch: The default resuming epoch number.
        regex_pattern: The pattern of the pretrained wieghts' filenames.
    """
    if resume_epoch < 0:
        return True
    if resume_path is None or not os.path.isdir(resume_path):
        raise ValueError(
            f"Cannot load weights from an unexisting path: {resume_epoch}"
        )
    epochs = get_existing_integers(resume_path, regex_pattern)
    if len(epochs) == 0:
        raise ValueError(
            f"The path {resume_epoch} does not contain any valid pre-loading"
            " file"
        )
    if resume_epoch not in epochs:
        raise ValueError(
            f"The selected epoch {resume_epoch} is not in the list of available"
            f" pretrained epochs: {epochs}"
        )
    return True


def save_args(args: ArgsDict) -> None:
    """Save the full configuration into `args.output`.

    Args:
        args: Configuration to save.
    """
    output = os.path.join(args.output, "cfg.yaml")

    yaml = YAML()
    with open(args.yaml, "r") as f:
        yaml_args = yaml.load(f)

    with open(output, "w") as f:
        for key, val in vars(args).items():
            if key in yaml_args:
                yaml_args[key] = val
            else:
                yaml_args[key] = str(val)
                yaml_args.yaml_add_eol_comment(
                    "created during script execution", key
                )
        yaml.default_flow_style = False
        yaml.dump(yaml_args, f)

    logger.info(f"Full configuration saved in {output}")
