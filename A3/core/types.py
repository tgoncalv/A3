import argparse
from typing import List, Union

import numpy as np
import numpy.typing as npt
import torch.utils.data
from addict import Dict as addict

ArgsDict = addict
NameSpace = argparse.Namespace
Parser = argparse.ArgumentParser

Numeric = Union[int, float]
SingleIntArray = Union[List[int], npt.NDArray[np.int_]]

DataLoader = torch.utils.data.DataLoader
