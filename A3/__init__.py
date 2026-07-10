import contextlib
import logging
import os

os.makedirs("logs", exist_ok=True)

DEFAULT_LOGGER = "logs/logger.log"
with contextlib.suppress(FileNotFoundError):
    os.remove(DEFAULT_LOGGER)

logging.basicConfig(
    level=logging.WARNING,
    format='[%(asctime)s][%(levelname)s][%(filename)s:%(lineno)d] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[logging.StreamHandler()],
)
