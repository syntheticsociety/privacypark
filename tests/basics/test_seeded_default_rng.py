from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from privacypark.utils.random import seeded_default_rng


def draw() -> int:
    """One unseeded default_rng draw, from a single call site."""
    return int(np.random.default_rng().integers(0, 2**31))


class TestSeededDefaultRng:
    def test_same_seed_replays(self) -> None:
        with seeded_default_rng(4242):
            first = draw()
        with seeded_default_rng(4242):
            second = draw()
        assert first == second

    def test_different_seeds_diverge(self) -> None:
        with seeded_default_rng(4242):
            first = draw()
        with seeded_default_rng(4243):
            second = draw()
        assert first != second

    def test_labels_separate_streams(self) -> None:
        """Two providers on one run seed must not draw the same numbers."""
        with seeded_default_rng(7, label="a"):
            first = draw()
        with seeded_default_rng(7, label="b"):
            second = draw()
        assert first != second

    def test_explicitly_seeded_calls_are_left_alone(self) -> None:
        with seeded_default_rng(4242):
            values = np.random.default_rng(99).integers(0, 100, size=5)
        assert np.array_equal(values, np.random.default_rng(99).integers(0, 100, size=5))

    def test_repeated_draws_from_one_site_do_not_repeat(self) -> None:
        with seeded_default_rng(4242):
            draws = [draw() for _ in range(8)]
        assert len(set(draws)) == 8

    def test_distinct_call_sites_get_distinct_streams(self) -> None:
        with seeded_default_rng(4242):
            first = int(np.random.default_rng().integers(0, 2**31))
            second = int(np.random.default_rng().integers(0, 2**31))
        assert first != second

    def test_unrelated_warm_up_does_not_shift_the_stream(self) -> None:
        """Call-site keying: draws elsewhere (e.g. SynthCity's import-time warm-up) leave a site's stream intact."""
        with seeded_default_rng(4242):
            np.random.default_rng()  # warm-up that only the first run performs
            cold = draw()
        with seeded_default_rng(4242):
            warm = draw()
        assert cold == warm


class TestGuardLifecycle:
    def test_restores_numpy_on_exit(self) -> None:
        before = np.random.default_rng
        with seeded_default_rng(1):
            assert np.random.default_rng is not before
        assert np.random.default_rng is before

    def test_restores_numpy_on_exception(self) -> None:
        before = np.random.default_rng
        with pytest.raises(RuntimeError), seeded_default_rng(1):
            raise RuntimeError
        assert np.random.default_rng is before

    def test_no_seed_is_a_no_op(self) -> None:
        before = np.random.default_rng
        with seeded_default_rng(None):
            assert np.random.default_rng is before


class TestTheStreamDoesNotDependOnWhereTheLibraryLives:
    @staticmethod
    def _draw_from(directory: Path) -> int:
        import importlib.util

        source = directory / "distribution.py"
        source.write_text(
            "import numpy as np\ndef draw():\n    return int(np.random.default_rng().integers(0, 2**31))\n"
        )
        spec = importlib.util.spec_from_file_location("synthcity.plugins.core.distribution", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with seeded_default_rng(4242, label="privbayes"):
            return module.draw()

    def test_two_install_prefixes_give_the_same_stream(self, tmp_path: Path) -> None:
        here = tmp_path / "home" / "envs"
        there = tmp_path / "opt" / "elsewhere" / "envs"
        here.mkdir(parents=True)
        there.mkdir(parents=True)

        assert self._draw_from(here) == self._draw_from(there)

    def test_a_caller_without_a_module_name_still_works(self) -> None:
        namespace: dict = {"np": np}
        exec(compile("value = int(np.random.default_rng().integers(0, 2**31))", "lib.py", "exec"), namespace)  # noqa: S102

        with seeded_default_rng(4242):
            exec(compile("value = int(np.random.default_rng().integers(0, 2**31))", "lib.py", "exec"), namespace)  # noqa: S102

        assert isinstance(namespace["value"], int)
