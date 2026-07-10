from pathlib import Path

ROOT_PATH = str(Path(__file__).parent.parent)
PRETRAINED_FILENAMES = r"checkpoint_([0-9]+)\.pth$"
PRETRAINED_FILENAMES_PREFIX = "checkpoint"
PRETRAINED_FILENAMES_SUFFIX = "([0-9]+)\.pth$"  #pyright: ignore # noqa
