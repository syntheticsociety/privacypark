"""Random utilities for privacypark."""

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
