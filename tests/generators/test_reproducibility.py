"""E2E reproducibility of one run with a real worker subprocess."""

from __future__ import annotations

import json
import subprocess
import sys

from pathlib import Path

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _run_worker(input_path: Path, output_path: Path, seed: int | None) -> Path:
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
    subprocess.run(  # noqa: S603 - a fixed argument list, no shell
        [sys.executable, "-m", "privacypark.generators.worker", str(params_path)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return output_path


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    directory = tmp_path_factory.mktemp("reproducibility")
    frame = pd.DataFrame(
        {
            "a": range(200),
            "b": [i * 0.5 for i in range(200)],
            "c": [f"cat{i % 4}" for i in range(200)],
        }
    )
    input_path = directory / "input.parquet"
    frame.to_parquet(input_path, index=False)

    seeds = {"first": 123, "replay": 123, "other_seed": 124, "unseeded": None}
    return {name: _run_worker(input_path, directory / f"{name}.parquet", seed) for name, seed in seeds.items()}


def test_the_same_seed_writes_a_byte_identical_file(runs: dict[str, Path]) -> None:
    assert runs["first"].read_bytes() == runs["replay"].read_bytes()


def test_a_different_seed_generates_different_data(runs: dict[str, Path]) -> None:
    assert not pd.read_parquet(runs["first"]).equals(pd.read_parquet(runs["other_seed"]))


def test_an_unseeded_run_still_generates_the_requested_rows(runs: dict[str, Path]) -> None:
    assert len(pd.read_parquet(runs["unseeded"])) == 50
