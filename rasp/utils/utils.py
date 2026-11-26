"""Random seeds and device selection."""

import random

import numpy as np
import torch


def set_seed(seed):
    """Fix all random seeds so that the same configuration gives the same result."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def choose_device(name):
    """auto: CUDA if available, then Apple MPS, then CPU. Any other name is passed to torch.device."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
