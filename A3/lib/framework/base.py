import logging

import torch
import torch.nn as nn

logger = logging.getLogger("__name__")


class BaseFramework(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self._device = torch.device("cpu")
        self._train = False

    def requires_grad(self, requires_grad: bool) -> None:
        """Set the `requires_grad` flag for all parameters."""
        for param in self.parameters():
            param.requires_grad = requires_grad

    def summary(self, indent: int = 0) -> str:
        """Summary of the model."""
        raise NotImplementedError

    def print_summary(self) -> None:
        """Print a summary of the model, this gives valuable information about
        each layers' parameters and the computational graph."""
        logger.info(self.summary())

    def forward(self) -> None:
        """Forward pass of the model."""
        raise NotImplementedError

    def load_weights(self, path: str) -> None:
        """Load the model weights."""
        logger.info(f"Loading {self.__class__.__name__} weights from {path}")
        self.load_state_dict(torch.load(path))

    def save_weights(self, path: str) -> None:
        """Save the model weights."""
        logger.info(f"Saving {self.__class__.__name__} weights to {path}")
        torch.save(self.state_dict(), path)
