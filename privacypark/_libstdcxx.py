"""Preload the environment's libstdc++ before any third-party imports.

This module must stay free of non-stdlib imports: it has to run before
anything that could load a C++ extension.
"""

from __future__ import annotations

import contextlib
import ctypes
import sys

from pathlib import Path


def preload_env_libstdcxx() -> None:
    """Fix bug with missing libstdc++ in some environments."""
    library = Path(sys.prefix, "lib", "libstdc++.so.6")
    if not library.exists():  # non-Linux, or an env without the conda package
        return
    with contextlib.suppress(OSError):
        ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
