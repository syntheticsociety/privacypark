"""Utils to help pick the device a model will run on, either CPU or GPU."""

from __future__ import annotations


def cuda_available() -> bool:
    """Whether PyTorch can see a usable CUDA device."""
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def torch_device() -> str:
    """The PyTorch device name to run on."""
    return "cuda" if cuda_available() else "cpu"
