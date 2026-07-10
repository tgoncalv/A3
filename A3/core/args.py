import os

from addict import Dict as addict
from ruamel.yaml import YAML

from .types import Parser
from .vars import ROOT_PATH

yaml = YAML(typ='safe')
default_yaml = os.path.join(ROOT_PATH, "cfg/default.yaml")
with open(default_yaml, "r") as f:
    DEFAULT_ARGS = addict(yaml.load(f))


def set_env_args(parser: Parser):
    """Parser's environment arguments.

    Args:
        parser: The Parser to update.
    """
    env = parser.add_argument_group("Environment")

    env.add_argument(
        "--yaml",
        type=str,
        help="Path to the yaml configuration file",
        default=DEFAULT_ARGS.yaml,
    )
    env.add_argument(
        "--seed",
        type=int,
        help="Value of the seed set to the library",
        default=DEFAULT_ARGS.seed,
    )
    env.add_argument(
        "--debug",
        help=(
            "Set `--debug` to run the script in debug mode. This will limit the"
            " GPU usage to one, run only one loop of the training/inference,"
            " and go through all the functions activated within a specific"
            " interval."
        ),
        action="store_true",
        default=DEFAULT_ARGS.debug,
    )


def set_output_args(parser: Parser):
    """Parser's output arguments.

    Args:
        parser: The Parser to update.
    """
    env = parser.add_argument_group("Output")

    env.add_argument(
        "--output",
        type=str,
        help="Path of the folder where all the output should be saved",
        required=True,
    )
    env.add_argument(
        "--logging",
        type=str,
        help=(
            "Set logging level (see"
            " https://docs.python.org/3/library/logging.html#logging-levels)"
        ),
        default=DEFAULT_ARGS.logging,
    )
    env.add_argument(
        "--logger_dir",
        type=str,
        help="Path to the logger folder",
        default=DEFAULT_ARGS.logger_dir,
    )
    env.add_argument(
        "--tensorboard_dir",
        type=str,
        help="Path to the tensorboard directory",
        default=DEFAULT_ARGS.tensorboard_dir,
    )
    env.add_argument(
        "--save_interval",
        type=int,
        help="Interval in epochs at which the model is saved",
        default=DEFAULT_ARGS.save_interval,
    )
    env.add_argument(
        "--test_interval",
        type=int,
        help="Interval in epochs at which a test is run",
        default=DEFAULT_ARGS.test_interval,
    )
    env.add_argument(
        "--sample_first",
        type=bool,
        help="Whether to sample one time beforehand",
        default=DEFAULT_ARGS.sample_first,
    )
    env.add_argument(
        "--sample_interval",
        type=int,
        help="Interval in epochs at which image samples are generated",
        default=DEFAULT_ARGS.sample_interval,
    )
    env.add_argument(
        "--sample_level",
        type=int,
        help=(
            "Set how much images to save, in terms of 'level'. Level 0 saves"
            " only necessary images, while level 1 and 2 save increasingly more"
            " images. Default level is 1."
        ),
        default=DEFAULT_ARGS.sample_level,
    )

def set_model_args(parser: Parser):
    """Parser's model arguments.

    Args:
        parser: The Parser to update.
    """
    env = parser.add_argument_group("Model")

    env.add_argument(
        "--model_name",
        type=str,
        help="Name of the model",
        default=DEFAULT_ARGS.model_name,
    )
    env.add_argument(
        "--model_subname",
        type=str,
        help="Subname of the model (ex: name of the running experiment)",
        default=DEFAULT_ARGS.model_subname,
    )
    env.add_argument(
        "--max_epoch",
        type=int,
        help="Maximum number of epoch",
        default=DEFAULT_ARGS.max_epoch,
    )
    env.add_argument(
        "--base_classifier",
        type=str,
        help="Base classifier.",
        default=DEFAULT_ARGS.base_classifier,
    )
    env.add_argument(
        "--use_a3m",
        help="Whether to Use a3m components.",
        action="store_true",
        default=DEFAULT_ARGS.use_a3m,
    )


def set_optimizer_args(parser: Parser):
    """Parser's optimizer arguments.

    Args:
        parser: The Parser to update.
    """
    env = parser.add_argument_group("Optimizer")

    env.add_argument(
        "--optimizer",
        type=str,
        help="Optimizer name.",
        default=DEFAULT_ARGS.optimizer,
    )
    env.add_argument(
        "--lr",
        type=float,
        help="Optimizer's learning rate.",
        default=DEFAULT_ARGS.lr,
    )
    env.add_argument(
        "--lr_scheduler",
        type=str,
        help=(
            "Learning rate scheduler. Either 'linear', 'step', 'plateau', or"
            " 'cosine'."
        ),
        default=DEFAULT_ARGS.lr_scheduler,
    )


def set_loss_args(parser: Parser):
    """Parser's loss arguments.

    Args:
        parser: The Parser to update.
    """
    # env = parser.add_argument_group("Loss")
    pass


def set_data_args(parser: Parser):
    """Parser's data arguments.

    Args:
        parser: The Parser to update.
    """
    env = parser.add_argument_group("Data")

    env.add_argument(
        "--dataset",
        type=str,
        help="Name of the dataset",
        default=DEFAULT_ARGS.dataset,
    )
    env.add_argument(
        "--input",
        type=str,
        help="Path to the images dataset",
        required=True,
    )
    env.add_argument(
        "--batch_size",
        type=int,
        help="Batch size",
        default=DEFAULT_ARGS.batch_size,
    )
    env.add_argument(
        "--train_max_img",
        type=int,
        help=(
            "Max number of images for training. Set it to `-1` if there"
            " is no limit, in which case all combination of source/target pair"
            " would be used. The pair images are made sure to belong to two"
            " different classes."
        ),
        default=DEFAULT_ARGS.train_max_img,
    )
    env.add_argument(
        "--test_max_img",
        type=int,
        help=(
            "Max number of images for test. Set it to `-1` if there"
            " is no limit, in which case all combination of source/target pair"
            " would be used. The pair images are made sure to belong to two"
            " different classes."
        ),
        default=DEFAULT_ARGS.test_max_img,
    )


def set_preload_args(parser: Parser):
    """Parser's preload arguments (pre-computed values/weights).

    Args:
        parser: The Parser to update.
    """
    env = parser.add_argument_group("Model")

    env.add_argument(
        "--resume_path",
        type=str,
        help=(
            "The path to the previously pretrained models. If the path doesn't"
            " exist, the model would be trained from the beginning."
        ),
    )
    env.add_argument(
        "--resume_epoch",
        type=int,
        help=(
            "Specify which pretrained model to use. `resume_path` can contain"
            " multiple number. If `resume_epoch` is set to 0, no weights would"
            " be loaded. If set to a positive number, the corresponding weights"
            " would be loaded (if existing).  If set to a negative number, the"
            " file with the biggest epoch number would be loaded (if existing)."
        ),
        default=DEFAULT_ARGS.resume_epoch,
    )
