"""E2E test of the summarize_profiles script."""

import json
import subprocess
import sys

from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[2] / "scripts" / "summarize_profiles.py"


def _profile(generator: str, device: str, rep: int, fit: float, generate: float, *, status: str = "succeeded") -> dict:
    gpu = device == "gpu"
    return {
        "run_id": f"modules.generation:{generator}:rep={rep}:sample",
        "generator": generator,
        "model": "synthcity:ctgan",
        "repetition": rep,
        "sample": "sample",
        "status": status,
        "seed": 1,
        "pixi_env": "env-synthcity" if gpu else "env-synthcity-cpu",
        "num_gpus": 1.0 if gpu else 0.0,
        "num_cpus": 1.0,
        "gpu_id": 0 if gpu else None,
        "cuda_visible_devices": "0" if gpu else "",
        "threads": 1,
        "process_id": 1234,
        "return_code": 0 if status == "succeeded" else 1,
        "error": None if status == "succeeded" else "boom",
        "max_rss_mb": 512.0,
        "phases": {
            "queue_wait": 0.0,
            "startup": 1.0,
            "import": 2.0,
            "fit": fit,
            "generate": generate,
            "process": fit + generate + 3.0,
        },
    }


def _write(tmp_path: Path, profile: dict) -> None:
    folder = tmp_path / "out" / f"rep={profile['repetition']}" / f"model={profile['generator']}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "sample.profile.json").write_text(json.dumps(profile))


def _summarize(*paths: Path) -> subprocess.CompletedProcess:
    command = [sys.executable, str(SCRIPT), *map(str, paths)]
    return subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603


def test_device_timings_and_failures(tmp_path: Path) -> None:
    # GPU fitting has a lower median; generation IQRs overlap.
    for rep, (cpu_fit, gpu_fit, cpu_gen, gpu_gen) in enumerate(
        [(12, 4, 1.0, 0.9), (13, 4.5, 1.1, 1.05), (14, 5, 1.2, 1.3)]
    ):
        _write(tmp_path, _profile("ctgan-cpu", "cpu", rep, cpu_fit, cpu_gen))
        _write(tmp_path, _profile("ctgan-gpu", "gpu", rep, gpu_fit, gpu_gen))
    failed = _profile("ctgan-cpu", "cpu", 3, 1, 1, status="failed")
    _write(tmp_path, failed)
    _write(tmp_path, {**_profile("ctgan-cpu", "cpu", 4, 1, 1, status="failed"), "outcome": "timeout"})

    result = _summarize(tmp_path / "out")

    assert result.returncode == 0, result.stderr
    assert "CPU/GPU median time ratio: 2.89" in result.stdout  # fit: medians 13s vs 4.5s
    assert "IQRs overlap" in result.stdout
    assert "ctgan-cpu (cpu): 1 failed" in result.stdout  # a profile without an outcome falls back to its status
    assert "ctgan-cpu (cpu): 1 timeout" in result.stdout
    assert "3 CPU / 3 GPU" in result.stdout
    assert "CPU rows: requested=unknown, returned=unknown" in result.stdout


def test_no_profiles(tmp_path: Path) -> None:
    result = _summarize(tmp_path)

    assert result.returncode == 1
    assert "No *.profile.json" in result.stderr


@pytest.mark.parametrize(
    ("metadata", "counts"),
    [
        ({"rows_requested": 100000, "rows_returned": 100000}, "requested=100000, returned=100000"),
        ({"rows_requested": 100000, "rows_returned": 2}, "requested=100000, returned=2-100000"),
        ({"rows_returned": 2}, "requested=100000 (+unknown), returned=2-100000"),
        ({"rows_requested": 100000}, "requested=100000, returned=100000 (+unknown)"),
        ({}, "requested=100000 (+unknown), returned=100000 (+unknown)"),
    ],
)
def test_timings_include_all_completed_runs(tmp_path: Path, metadata: dict, counts: str) -> None:
    for device, fit in [("cpu", 12), ("gpu", 4)]:
        profile = _profile(f"ctgan-{device}", device, 0, fit, 1)
        profile["metadata"] = {"rows_requested": 100000, "rows_returned": 100000}
        _write(tmp_path, profile)
    profile = _profile("ctgan-cpu", "cpu", 1, 12, 1)
    profile["metadata"] = metadata
    _write(tmp_path, profile)

    result = _summarize(tmp_path / "out")

    assert result.returncode == 0, result.stderr
    assert "2 CPU / 1 GPU" in result.stdout
    assert "CPU/GPU median time ratio: 3.00" in result.stdout
    assert f"CPU rows: {counts}" in result.stdout
    assert "GPU rows: requested=100000, returned=100000" in result.stdout
    assert "rows_requested" in result.stdout
    assert "rows_returned" in result.stdout
