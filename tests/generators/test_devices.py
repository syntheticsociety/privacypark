"""Tests for GPU discovery, which has to work from an environment without CUDA packages."""

from __future__ import annotations

import subprocess

from privacypark.generators.devices import available_gpu_count, machine_gpu_count


LISTING = "GPU 0: NVIDIA L40S (UUID: GPU-aaa)\nGPU 1: NVIDIA L40S (UUID: GPU-bbb)\n"


def test_counts_the_gpus_the_driver_reports(mocker) -> None:
    mocker.patch("privacypark.generators.devices.shutil.which", return_value="/usr/bin/nvidia-smi")
    mocker.patch(
        "privacypark.generators.devices.subprocess.run",
        return_value=subprocess.CompletedProcess([], returncode=0, stdout=LISTING, stderr=""),
    )

    assert machine_gpu_count() == 2


def test_reports_no_gpus_without_a_driver(mocker) -> None:
    mocker.patch("privacypark.generators.devices.shutil.which", return_value=None)

    assert machine_gpu_count() == 0


def test_reports_no_gpus_when_the_driver_call_fails(mocker) -> None:
    mocker.patch("privacypark.generators.devices.shutil.which", return_value="/usr/bin/nvidia-smi")
    mocker.patch("privacypark.generators.devices.subprocess.run", side_effect=OSError("boom"))

    assert machine_gpu_count() == 0


def test_reports_no_gpus_when_the_driver_errors_out(mocker) -> None:
    mocker.patch("privacypark.generators.devices.shutil.which", return_value="/usr/bin/nvidia-smi")
    mocker.patch(
        "privacypark.generators.devices.subprocess.run",
        return_value=subprocess.CompletedProcess([], returncode=9, stdout="", stderr="driver mismatch"),
    )

    assert machine_gpu_count() == 0


def test_available_count_falls_back_to_the_machine_without_a_mask(mocker, monkeypatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    mocker.patch("privacypark.generators.devices.machine_gpu_count", return_value=4)

    assert available_gpu_count() == 4


def test_available_count_honours_a_mask(mocker, monkeypatch) -> None:
    """A scheduler handing us part of a shared node must not leave us claiming the whole of it."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    mocker.patch("privacypark.generators.devices.machine_gpu_count", return_value=4)

    assert available_gpu_count() == 2


def test_available_count_stops_at_the_first_invalid_entry(mocker, monkeypatch) -> None:
    """CUDA reads the list only up to the first entry that names no device."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,,2")
    mocker.patch("privacypark.generators.devices.machine_gpu_count", return_value=4)

    assert available_gpu_count() == 2


def test_available_count_never_exceeds_the_machine(mocker, monkeypatch) -> None:
    """A mask naming more devices than exist cannot invent them."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    mocker.patch("privacypark.generators.devices.machine_gpu_count", return_value=2)

    assert available_gpu_count() == 2


def test_available_count_is_zero_when_the_mask_disables_gpus(mocker, monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    mocker.patch("privacypark.generators.devices.machine_gpu_count", return_value=4)

    assert available_gpu_count() == 0
