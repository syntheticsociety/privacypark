"""Utils to help pick the device a model will run on, either CPU or GPU."""

from __future__ import annotations

import shutil
import subprocess

from privacypark.utils.resources import visible_cuda_devices


def machine_gpu_count() -> int:
    """How many GPUs this machine has, regardless of what the calling environment can use.

    The orchestrator runs in an environment without CUDA packages, so it has to ask the driver
    rather than a framework: a CPU-only PyTorch reports zero devices on a machine full of them.
    """
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return 0
    try:
        result = subprocess.run(  # noqa: S603
            [nvidia_smi, "--list-gpus"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return 0
    if result.returncode != 0:
        return 0
    return sum(1 for line in result.stdout.splitlines() if line.startswith("GPU "))


def available_gpu_count() -> int:
    """How many GPUs this process may use, honouring any CUDA_VISIBLE_DEVICES mask.

    ``nvidia-smi`` reports every device on the host, so a scheduler that hands us a subset of a
    shared node would otherwise leave us claiming GPUs we cannot open.
    """
    visible = visible_cuda_devices()
    if visible is None:
        return machine_gpu_count()
    return min(machine_gpu_count(), len(visible))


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
