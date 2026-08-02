"""Reproducibility regression tests: seed derivation and pipeline runs."""

import json
import os
import subprocess
import sys

from pathlib import Path

import pandas as pd
import pytest

from privacypark.utils import random as pp_random
from privacypark.utils.random import derive_seed


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class TestDeriveSeed:
    """The seed derivation must be collision-free and stable across processes."""

    def test_returns_none_when_unseeded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(pp_random, "RANDOM_SEED", None)
        assert derive_seed(0, "gen", "sample") is None
        assert derive_seed(0, "gen", "sample", base=1234) is not None

    def test_defaults_to_global_seed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(pp_random, "RANDOM_SEED", 99)
        assert derive_seed(1, "gen") == derive_seed(1, "gen", base=99)

    def test_each_part_changes_the_seed(self) -> None:
        reference = derive_seed(0, "generator", "sample", base=1234)
        assert reference != derive_seed(1, "generator", "sample", base=1234)
        assert reference != derive_seed(0, "other", "sample", base=1234)
        assert reference != derive_seed(0, "generator", "other", base=1234)
        assert reference != derive_seed(0, "generator", "sample", base=1235)

    def test_valid_for_pythonhashseed(self) -> None:
        # PYTHONHASHSEED accepts [0, 4294967295]; derive_seed feeds it directly.
        seed = derive_seed(3, "generator", "sample", base=1234)
        assert seed is not None
        assert 0 <= seed < 2**32

    def test_stable_across_processes_and_hash_seeds(self) -> None:
        """The derivation must not depend on per-process state such as hash randomisation."""
        code = "from privacypark.utils.random import derive_seed; print(derive_seed(2, 'gen', 'sample', base=1234))"
        outputs = []
        for hash_seed in ("0", "424242"):
            result = subprocess.run(  # noqa: S603
                [sys.executable, "-c", code],
                env={**os.environ, "PYTHONHASHSEED": hash_seed},
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            outputs.append(int(result.stdout.strip()))
        assert outputs[0] == outputs[1] == derive_seed(2, "gen", "sample", base=1234)


class TestSeedWorker:
    """End-to-end seed test with the real worker subprocess."""

    @pytest.fixture
    def input_path(self, tmp_path: Path) -> Path:
        data = pd.DataFrame(
            {
                "a": range(200),
                "b": [i * 0.5 for i in range(200)],
                "c": [f"cat{i % 4}" for i in range(200)],
            }
        )
        path = tmp_path / "input.parquet"
        data.to_parquet(path, index=False)
        return path

    def _run_worker(self, input_path: Path, output_path: Path, seed: int | None) -> None:
        params_path = output_path.with_suffix(".params.json")
        params_path.write_text(
            json.dumps(
                {
                    "model": "builtin:resample",
                    "input": str(input_path),
                    "output": str(output_path),
                    "count": 50,
                    "seed": seed,
                }
            )
        )
        command = [
            sys.executable,
            "-m",
            "privacypark.generators.worker",
            str(params_path),
        ]
        subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)  # noqa: S603

    def test_same_seed_is_byte_identical(self, input_path: Path, tmp_path: Path) -> None:
        first, second = tmp_path / "first.parquet", tmp_path / "second.parquet"
        self._run_worker(input_path, first, seed=123)
        self._run_worker(input_path, second, seed=123)
        assert first.read_bytes() == second.read_bytes()

    def test_different_seed_differs(self, input_path: Path, tmp_path: Path) -> None:
        first, second = tmp_path / "first.parquet", tmp_path / "second.parquet"
        self._run_worker(input_path, first, seed=123)
        self._run_worker(input_path, second, seed=124)
        assert not pd.read_parquet(first).equals(pd.read_parquet(second))

    def test_unseeded_run_works(self, input_path: Path, tmp_path: Path) -> None:
        output = tmp_path / "unseeded.parquet"
        self._run_worker(input_path, output, seed=None)
        assert len(pd.read_parquet(output)) == 50
