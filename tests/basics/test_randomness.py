"""Seeding, seed derivation, and our replacement for numpy default_rng."""

from __future__ import annotations

import os
import random
import subprocess
import sys

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch

from privacypark.utils import deterministic, seed_random
from privacypark.utils import random as pp_random
from privacypark.utils.random import derive_seed, seeded_default_rng


PROJECT_ROOT = Path(__file__).resolve().parents[2]

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


@pytest.fixture(autouse=True)
def _restore_seeding_settings() -> Iterator[None]:
    # seed_random changes torch settings for the whole process. They must not leak into later tests.
    cudnn = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    yield
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = cudnn
    torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def fingerprint(device: str = "cpu") -> tuple[float, ...]:
    """Randomness fingerprint that draws from pure Python, numpy, and PyTorch."""
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3), torch.nn.Dropout(0.5)).to(device)
    loss = net(torch.randn(4, 3, 16, 16, device=device)).sum()
    loss.backward()
    return (
        random.random(),
        np.random.random(),  # noqa: NPY002 - seed_random seeds numpy's legacy generator
        float(loss.detach()),
        float(next(net.parameters()).grad.sum()),
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
class TestSeedRandomIsReproducible:
    def test_the_same_seed_replays_every_generator(self, device: str) -> None:
        seed_random(7)
        first = fingerprint(device)

        seed_random(7)

        assert fingerprint(device) == first

    def test_a_different_seed_diverges(self, device: str) -> None:
        seed_random(7)
        first = fingerprint(device)

        seed_random(8)

        assert fingerprint(device) != first


class TestTorchAndCudnnSettings:
    def test_cudnn_is_pinned_even_when_the_process_starts_undeterministic(self) -> None:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = False, True

        seed_random(7)

        assert torch.backends.cudnn.deterministic
        assert not torch.backends.cudnn.benchmark

    def test_a_strict_run_asks_torch_for_deterministic_kernels_but_only_warns(self) -> None:
        seed_random(7, strict=True)

        assert torch.are_deterministic_algorithms_enabled()
        assert torch.is_deterministic_algorithms_warn_only_enabled()

    def test_a_kernel_without_a_deterministic_implementation_warns_rather_than_raises(self) -> None:
        from torch._prims_common import alert_not_deterministic

        seed_random(7, strict=True)

        with pytest.warns(UserWarning, match="does not have a deterministic implementation"):
            alert_not_deterministic("a_provider_kernel")

    def test_deterministic_kernels_stay_off_unless_the_run_is_strict(self) -> None:
        seed_random(7)

        assert not torch.are_deterministic_algorithms_enabled()

    def test_an_unseeded_run_changes_no_setting(self) -> None:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = False, True

        seed_random(None, strict=True)

        assert not torch.backends.cudnn.deterministic
        assert torch.backends.cudnn.benchmark
        assert not torch.are_deterministic_algorithms_enabled()

    def test_random_and_numpy_are_still_seeded_when_torch_is_absent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "torch", None)  # several provider environments ship no torch

        seed_random(7)
        first = (random.random(), np.random.random())  # noqa: NPY002 - the legacy generator
        seed_random(7)

        assert (random.random(), np.random.random()) == first  # noqa: NPY002


_SEEDING_PROBE = """
import random

import torch

from privacypark.utils.random import derive_seed, seed_random

seed = derive_seed(2, "gen", "sample", base=1234)
seed_random(seed)
print(seed, random.random(), torch.rand(3).sum().item())
"""


class TestSeedDerivation:
    def test_it_returns_none_only_when_the_run_is_unseeded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(pp_random, "RANDOM_SEED", None)
        assert derive_seed(0, "gen", "sample") is None

        monkeypatch.setattr(pp_random, "RANDOM_SEED", 99)
        assert derive_seed(1, "gen") == derive_seed(1, "gen", base=99)

    def test_every_part_changes_the_derived_seed(self) -> None:
        reference = derive_seed(0, "generator", "sample", base=1234)

        assert reference != derive_seed(1, "generator", "sample", base=1234)
        assert reference != derive_seed(0, "other", "sample", base=1234)
        assert reference != derive_seed(0, "generator", "other", base=1234)
        assert reference != derive_seed(0, "generator", "sample", base=1235)

    def test_it_stays_within_the_range_pythonhashseed_accepts(self) -> None:
        # flow.py passes a derived seed straight to PYTHONHASHSEED, which accepts [0, 4294967295].
        seed = derive_seed(3, "generator", "sample", base=1234)

        assert seed is not None
        assert 0 <= seed < 2**32

    def test_the_derived_seed_and_its_draws_are_stable_across_processes(self) -> None:
        outputs = {self._probe("0"), self._probe("424242")}

        assert len(outputs) == 1
        assert outputs.pop().split()[0] == str(derive_seed(2, "gen", "sample", base=1234))

    @staticmethod
    def _probe(hash_seed: str) -> str:
        result = subprocess.run(  # noqa: S603 - a fixed argument list, no shell
            [sys.executable, "-c", _SEEDING_PROBE],
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()


def _unseeded_draw() -> int:
    """Draw once from an unseeded default_rng."""
    return int(np.random.default_rng().integers(0, 2**31))


class TestSeededDefaultRng:
    def test_the_same_seed_replays_but_another_label_does_not(self) -> None:
        with seeded_default_rng(4242):
            first = _unseeded_draw()
        with seeded_default_rng(4242):
            assert _unseeded_draw() == first
        with seeded_default_rng(4242, label="another_model"):
            assert _unseeded_draw() != first  # two generators in one run must not draw alike

    def test_every_draw_from_one_call_site_differs(self) -> None:
        with seeded_default_rng(4242):
            draws = [_unseeded_draw() for _ in range(8)]

        assert len(set(draws)) == 8

    def test_a_generator_the_caller_seeded_itself_is_left_alone(self) -> None:
        with seeded_default_rng(4242):
            positional = np.random.default_rng(99).integers(0, 100, size=5)
            keyword = np.random.default_rng(seed=99).integers(0, 100, size=5)  # TabPFN calls it this way

        assert np.array_equal(positional, np.random.default_rng(99).integers(0, 100, size=5))
        assert np.array_equal(keyword, positional)

    def test_a_draw_elsewhere_does_not_shift_a_call_site(self) -> None:
        with seeded_default_rng(4242):
            np.random.default_rng()  # a warm-up that only the first run performs
            cold = _unseeded_draw()
        with seeded_default_rng(4242):
            assert _unseeded_draw() == cold

    def test_numpy_is_restored_even_when_the_body_raises(self) -> None:
        before = np.random.default_rng

        with pytest.raises(RuntimeError), seeded_default_rng(1):
            raise RuntimeError

        assert np.random.default_rng is before

    def test_it_replaces_numpy_only_for_a_seeded_run(self) -> None:
        before = np.random.default_rng

        with seeded_default_rng(None):
            assert np.random.default_rng is before
        with seeded_default_rng(1):
            assert np.random.default_rng is not before


@deterministic
def _seeded_draw() -> tuple[float, float, float]:
    return random.random(), np.random.random(), torch.rand(1).item()  # noqa: NPY002 - the legacy generator


class TestDeterministicDecorator:
    def test_the_seed_and_its_offset_decide_the_draw(self) -> None:
        assert _seeded_draw(_random_seed=42) == _seeded_draw(_random_seed=42)
        assert _seeded_draw(_random_seed=42) != _seeded_draw(_random_seed=43)
        assert _seeded_draw(_random_seed=41, _random_seed_offset=1) == _seeded_draw(_random_seed=42)

    def test_seed_zero_is_used_as_is_rather_than_treated_as_falsy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(pp_random, "RANDOM_SEED", 42)

        assert _seeded_draw(_random_seed=0) == _seeded_draw(_random_seed=0)
        assert _seeded_draw(_random_seed=0) != _seeded_draw()  # equal if 0 fell back to RANDOM_SEED

    def test_it_falls_back_to_the_seed_of_the_run(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(pp_random, "RANDOM_SEED", 42)
        first = _seeded_draw()

        monkeypatch.setattr(pp_random, "RANDOM_SEED", 43)

        assert _seeded_draw() != first

    def test_it_refuses_async_functions(self) -> None:
        # Async functions should use make_rng instead
        with pytest.raises(TypeError, match="async"):

            @deterministic
            async def _bad() -> int:
                return 0
