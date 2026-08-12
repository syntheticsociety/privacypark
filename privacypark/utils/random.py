"""Random utilities for privacypark."""

import contextlib
import sys
import zlib

from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import numpy as np


RANDOM_SEED: int | None = None  # Global random seed for reproducibility (None means "do not seed")


STRICT_DETERMINISM: bool = False  # When True, seed_random also enables deterministic torch/cuDNN kernels


def seed_random(seed: int | None, *, strict: bool = False) -> None:
    """Seed all random number generators.

    Deterministic cuDNN kernels are enabled by default: without them, the same seed might not give the same results
    across runs, because of cuDNN convolution algorithms.

    With ``strict=True``, additionally enable ``torch.use_deterministic_algorithms``, which covers non-cuDNN
    kernels too. This trades speed for reproducibility and requires ``CUBLAS_WORKSPACE_CONFIG`` to be set before
    CUDA initialises (see flow.py). Some nondeterminism remains possible, e.g. from code without deterministic
    kernels.
    """
    if seed is None:
        return

    import random

    random.seed(seed)

    try:
        import numpy.random

        numpy.random.seed(seed)  # noqa: NPY002
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if strict:
            torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def derive_seed(*parts: object, base: int | None = None) -> int | None:
    """Derive a collision-free per-run seed from ``base`` and stable key parts.

    Each part is hashed with CRC32 (stable across processes, unlike ``hash()``)
    and fed to `numpy.random.SeedSequence` as spawn key, so runs that differ
    in any part get statistically independent seeds. Returns None when ``base``
    (defaulting to ``RANDOM_SEED``) is None, i.e. "do not seed".
    """
    if base is None:
        base = RANDOM_SEED
    if base is None:
        return None
    key = tuple(zlib.crc32(str(part).encode()) for part in parts)
    return int(np.random.SeedSequence(entropy=base, spawn_key=key).generate_state(1)[0])


@contextlib.contextmanager
def seeded_default_rng(seed: int | None, *, label: str = "") -> Iterator[None]:
    """Make unseeded ``numpy.random.default_rng()`` calls follow ``seed`` instead of OS entropy.

    ``numpy.random.seed`` only seeds numpy's *legacy* global generator. synthcity
    (``plugins/core/distribution.py``) and diffprivlib build their own unseeded ``default_rng()``.
    """
    if seed is None:
        yield
        return

    original = np.random.default_rng
    base_seed = seed
    draws: Counter[str] = Counter()

    def default_rng(seed=None):
        # Do not change this parameter name, same libraries like TabPFN calls ``default_rng(seed=...)
        if seed is not None:
            return original(seed)
        frame = sys._getframe(1)  # noqa: SLF001 - identifies the caller
        module = frame.f_globals.get("__name__") or Path(frame.f_code.co_filename).name
        site = f"{module}:{frame.f_lineno}"
        draws[site] += 1
        return original(derive_seed(label, site, draws[site], base=base_seed))

    np.random.default_rng = default_rng
    try:
        yield
    finally:
        np.random.default_rng = original


def make_rng(seed: int | None = None, offset: int = 0) -> np.random.Generator:
    """Return a local numpy `Generator`, defaulting to ``RANDOM_SEED + offset``.

    Use this in async code paths instead of `@deterministic` so concurrent
    coroutines don't race on process-global RNG state.
    """

    if seed is None:
        seed = RANDOM_SEED
    if seed is None:
        return np.random.default_rng()
    return np.random.default_rng(seed + offset)
