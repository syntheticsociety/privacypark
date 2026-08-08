import asyncio
import json
import signal

from pathlib import Path

import pandas as pd
import pytest

from privacypark.datatypes.workflow import Generator
from privacypark.generators.flow import GeneratorProcessError, SingleRunGenerator
from privacypark.ui.runtime import RuntimeMonitor
from privacypark.utils.resources import ResourcePool


def _runner(
    tmp_path: Path,
    *,
    generator: Generator | None = None,
    monitor: RuntimeMonitor | None = None,
    timeout: int | None = None,
) -> SingleRunGenerator:
    return SingleRunGenerator(
        module_name="module.generation",
        sample_df_path=tmp_path / "sample.csv",
        domain_path=tmp_path / "sample.csv.json",
        generator_config=generator or Generator(model="builtin:head", name="head"),
        rep=0,
        synth_count=1,
        output_path=tmp_path / "out",
        resource_pool=ResourcePool(num_gpus=0, num_cpus=1, monitor=monitor),
        timeout=timeout,
    )


@pytest.mark.asyncio
async def test_worker_parameters_are_written_to_file(tmp_path: Path, mocker) -> None:
    large_value = "x" * 200_000
    runner = _runner(
        tmp_path,
        generator=Generator(
            model="builtin:head",
            name="head",
            model_params={"categories": large_value},
            fit_params={"fit": True},
            gen_params={"generate": True},
        ),
    )
    mocker.patch.object(pd.DataFrame, "to_parquet")
    bounds = {"x": {"min": 0, "max": 1}}

    params_path, output_path, seed = await runner._write_input(pd.DataFrame({"x": [1]}), tmp_path, bounds)
    params = json.loads(params_path.read_text())
    command = runner._build_worker_command(params_path=params_path)

    assert params["model_params"]["categories"] == large_value
    assert params["fit_params"] == {"fit": True}
    assert params["gen_params"] == {"generate": True}
    assert params["bounds"] == bounds
    assert params["output"] == str(output_path)
    assert params["seed"] == seed
    assert large_value not in command
    assert command[-1] == str(params_path)


@pytest.mark.asyncio
async def test_worker_starts_in_scratch_directory(tmp_path: Path, mocker) -> None:
    runner = _runner(tmp_path)
    start_process = mocker.patch.object(runner, "_start_process", side_effect=RuntimeError("stop"))

    with pytest.raises(RuntimeError, match="stop"):
        await runner.run_generator_process(pd.DataFrame({"x": [1]}))

    scratch_dir = start_process.call_args.kwargs["cwd"]
    assert scratch_dir.is_absolute()
    assert Path(start_process.call_args.args[0][-1]).parent == scratch_dir


@pytest.mark.asyncio
async def test_generator_process_succeeds(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    source = pd.DataFrame({"x": [1, 2]})

    result = await runner.run_generator_process(source)

    pd.testing.assert_frame_equal(result.reset_index(drop=True), source.head(1))


@pytest.mark.asyncio
async def test_generator_process_reports_failure(tmp_path: Path) -> None:
    monitor = RuntimeMonitor()
    runner = _runner(
        tmp_path,
        generator=Generator(model="builtin:missing", name="missing"),
        monitor=monitor,
    )

    with pytest.raises(GeneratorProcessError, match="Model not found") as exc_info:
        await runner.run_generator_process(pd.DataFrame({"x": [1]}))

    assert exc_info.value.return_code != 0
    (record,) = monitor.snapshot().processes
    assert record.status == "failed"
    assert record.return_code == exc_info.value.return_code


@pytest.mark.asyncio
async def test_killed_worker_is_reported_as_killed(tmp_path: Path) -> None:
    """A worker killed by a signal prints no traceback, so name the signal instead.

    Without this, the OOM killer's victims are reported through whatever noise the
    library happened to write to stderr while importing -- usually an unrelated warning.
    """
    runner = _runner(tmp_path)

    with pytest.raises(GeneratorProcessError) as exc_info:
        await runner._load_result(tmp_path / "missing.parquet", -signal.SIGKILL, [], ["harmless import warning"])

    assert "SIGKILL" in str(exc_info.value)
    assert "out-of-memory" in str(exc_info.value)
    assert "harmless import warning" in str(exc_info.value)
    assert exc_info.value.return_code == -signal.SIGKILL


@pytest.mark.asyncio
async def test_drain_cancellation_terminates_child(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    process = await asyncio.create_subprocess_exec(
        "sleep",
        "30",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    task = asyncio.create_task(runner._wait_for_process(process))
    await asyncio.sleep(0.05)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert process.returncode is not None


@pytest.mark.asyncio
async def test_worker_that_never_finishes_is_stopped(tmp_path: Path) -> None:
    runner = _runner(tmp_path, timeout=1)
    process = await asyncio.create_subprocess_exec(
        "sleep",
        "30",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )

    with pytest.raises(GeneratorProcessError, match="did not finish within 1s"):
        await runner._run_until_timeout(process)

    assert process.returncode is not None
