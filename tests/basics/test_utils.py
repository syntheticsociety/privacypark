import inspect
import random

import numpy as np
import pytest
import torch

from privacypark import utils
from privacypark.utils import deterministic, seed_random


utils.random.RANDOM_SEED = 42
seed_random(1234)


@deterministic
def sample_random():
    return random.random(), np.random.random(), torch.rand(1).item()


@deterministic
async def sample_random_async():
    return random.random(), np.random.random(), torch.rand(1).item()


def test_deterministic_sync():
    # Same seed should produce same results
    result1 = sample_random(_random_seed=42)
    result2 = sample_random(_random_seed=42)
    assert np.allclose(result1, result2)

    # Different seeds should produce different results
    result3 = sample_random(_random_seed=43)
    assert result1 != result3


@pytest.mark.asyncio
async def test_deterministic_async():
    # Same seed should produce same results
    result1 = await sample_random_async(_random_seed=42)
    result2 = await sample_random_async(_random_seed=42)
    assert np.allclose(result1, result2)

    # Different seeds should produce different results
    result3 = await sample_random_async(_random_seed=43)
    assert result1 != result3


def test_seed_offset():
    # Test offset functionality
    result1 = sample_random(_random_seed=42, _random_seed_offset=0)
    result2 = sample_random(_random_seed=41, _random_seed_offset=1)
    assert np.allclose(result1, result2)


def test_signature_preservation():
    # Test that original function signature is preserved with added parameters
    sig = inspect.signature(sample_random)
    params = dict(sig.parameters)

    assert "_random_seed" in params
    assert "_random_seed_offset" in params
    assert params["_random_seed"].default is None
    assert params["_random_seed_offset"].default == 0


@pytest.mark.parametrize("seed", [42, 100, 999])
def test_multiple_seeds(seed):
    # Test consistency across multiple seeds
    results = [sample_random(_random_seed=seed) for _ in range(3)]
    assert all(np.allclose(results[0], r) for r in results)


def test_global_random_seed():
    # Test using module-level RANDOM_SEED
    original_seed = utils.RANDOM_SEED

    try:
        utils.random.RANDOM_SEED = 42
        result1 = sample_random()
        result2 = sample_random()
        assert np.allclose(result1, result2)

        utils.random.RANDOM_SEED = 43
        result3 = sample_random()
        assert result1 != result3
    finally:
        utils.random.RANDOM_SEED = original_seed
