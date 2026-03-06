"""Reproducibility utilities — global seed management."""
import os
import random

import numpy as np
import torch


def set_global_seed(seed: int = 42) -> None:
    """Set all random seeds for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    # Ensure deterministic operations where possible.
    # Note: some CUDA ops may still be non-deterministic with certain GPU architectures.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
