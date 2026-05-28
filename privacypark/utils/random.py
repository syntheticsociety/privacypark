"""Random utilities for privacypark."""

import numpy as np


RANDOM_SEED: int | None = 1234  # Global random seed for reproducibility


def seed_random(seed: int | None) -> None:
    """Seed all random number generators."""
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
    except ImportError:
        pass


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
