"""
utils/seed.py
=============
Reproducibility utilities – fix all random seeds across Python, NumPy,
PyTorch (CPU + CUDA), and optionally make cuDNN deterministic.

Author: Research Team
"""

import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """
    Fix all random seeds for full reproducibility.

    Parameters
    ----------
    seed : int
        The global seed value.
    deterministic : bool
        If True, force cuDNN to use deterministic algorithms.
        This may slow training slightly.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # for multi-GPU

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        # benchmark=True can speed up conv ops when input sizes are fixed
        torch.backends.cudnn.benchmark = True

    print(f"[Seed] All random seeds set to {seed}. Deterministic={deterministic}")


def get_device(device_str: str = "auto") -> torch.device:
    """
    Resolve the compute device.

    Parameters
    ----------
    device_str : str
        "auto"  → CUDA if available, else CPU
        "cuda"  → force CUDA (raises if unavailable)
        "cpu"   → force CPU

    Returns
    -------
    torch.device
    """
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(device)
        gpu_mem  = torch.cuda.get_device_properties(device).total_memory / 1e9
        print(f"[Device] Using GPU: {gpu_name}  ({gpu_mem:.1f} GB)")
    else:
        print("[Device] Using CPU – training will be slow.")

    return device
