"""Random utilities for privacypark."""

import random

import numpy.random
import torch.random


RANDOM_SEED = 1234  # Global random seed for reproducibility


def seed_random(seed):
    """Seed all random number generators."""
    if seed is None:
        return

    random.seed(seed)
    numpy.random.seed(seed)  # noqa: NPY002
    torch.random.manual_seed(seed)
