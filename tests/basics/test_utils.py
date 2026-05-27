import inspect
import random

import numpy as np
import pytest
import torch

from hypothesis import given
from hypothesis import strategies as st

from privacypark import utils
from privacypark.utils import deterministic, seed_random


@pytest.fixture(autouse=True)
def setup_random() -> None:
    """Setup random seeds for all tests."""
    utils.random.RANDOM_SEED = 42
    seed_random(1234)


@deterministic
def sample_random() -> tuple[float, float, float]:
    return random.random(), np.random.random(), torch.rand(1).item()  # noqa: NPY002


@deterministic
async def sample_random_async() -> tuple[float, float, float]:
    return random.random(), np.random.random(), torch.rand(1).item()  # noqa: NPY002


class TestDeterministic:
    def test_sync_deterministic(self) -> None:
        """Test deterministic behavior with sync functions."""
        result1 = sample_random(_random_seed=42)
        result2 = sample_random(_random_seed=42)
        assert np.allclose(result1, result2)

        result3 = sample_random(_random_seed=43)
        assert not np.allclose(result1, result3)

    @pytest.mark.asyncio
    async def test_async_deterministic(self) -> None:
        """Test deterministic behavior with async functions."""
        result1 = await sample_random_async(_random_seed=42)
        result2 = await sample_random_async(_random_seed=42)
        assert np.allclose(result1, result2)

        result3 = await sample_random_async(_random_seed=43)
        assert not np.allclose(result1, result3)

    def test_seed_offset(self) -> None:
        """Test offset functionality produces equivalent results."""
        result1 = sample_random(_random_seed=42, _random_seed_offset=0)
        result2 = sample_random(_random_seed=41, _random_seed_offset=1)
        assert np.allclose(result1, result2)

    def test_signature_preservation(self) -> None:
        """Test that decorator preserves original signature with added parameters."""
        sig = inspect.signature(sample_random)
        params = sig.parameters

        assert "_random_seed" in params
        assert "_random_seed_offset" in params
        assert params["_random_seed"].default is None
        assert params["_random_seed_offset"].default == 0

    @given(seed=st.integers(min_value=0, max_value=2**31 - 1))
    def test_consistency_across_calls(self, seed: int) -> None:
        """Test that same seed produces consistent results across multiple calls."""
        results = [sample_random(_random_seed=seed) for _ in range(3)]
        assert all(np.allclose(results[0], result) for result in results[1:])

    def test_seed_zero_is_honored(self) -> None:
        """Seed 0 must be used as-is, not treated as falsy and replaced by RANDOM_SEED."""
        result_zero = sample_random(_random_seed=0)
        assert np.allclose(result_zero, sample_random(_random_seed=0))
        assert not np.allclose(result_zero, sample_random())

    def test_global_random_seed(self, mocker) -> None:
        """Test using module-level RANDOM_SEED."""
        mocker.patch.object(utils.random, "RANDOM_SEED", 42)
        result1 = sample_random()
        result2 = sample_random()
        assert np.allclose(result1, result2)

        mocker.patch.object(utils.random, "RANDOM_SEED", 43)
        result3 = sample_random()
        assert not np.allclose(result1, result3)
