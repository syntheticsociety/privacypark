import asyncio
import json
import logging
import signal
import sys

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from privacypark.datatypes import DomainConfig
from privacypark.datatypes.workflow import Generator
from privacypark.generators import worker_runner
from privacypark.generators.flow import SingleRunGenerator, domain_summary_path
from privacypark.generators.preprocessing import domain_summary, transform_data
from privacypark.generators.profiling import RunProfile, WorkerTimings
from privacypark.generators.registry import GeneratorRegistry
from privacypark.generators.worker import WORKER_LOG_PREFIX, MarkedRecordFormatter, _cap_torch_gpu_memory
from privacypark.generators.worker_runner import GeneratorProcessError, WorkerRunner
from privacypark.ui.runtime import INACTIVE_MONITOR, InactiveMonitor, RuntimeMonitor
from privacypark.utils.resources import ResourcePool
from privacypark.utils.stream_pipe import OutputReader

from tests.generators.preprocessing.factories import encode, write_domain_summary


def _runner(
    tmp_path: Path,
    *,
    generator: Generator | None = None,
    monitor: RuntimeMonitor | InactiveMonitor = INACTIVE_MONITOR,
    timeout: int | None = None,
    attempts: int = 1,
) -> WorkerRunner:
    generator = generator or Generator(model="builtin:head", name="head")
    provider, _ = GeneratorRegistry.resolve_config(generator)
    output_path = tmp_path / "out"
    output_path.mkdir(parents=True, exist_ok=True)
    return WorkerRunner(
        run_id=f"module.generation:{generator.name}:rep=0:sample",
        generator_config=generator,
        provider_config=provider,
        rep=0,
        sample_name="sample",
        synth_count=1,
        worker_log_path=output_path / "sample.worker.log",
        profile_path=output_path / "sample.profile.json",
        resource_pool=ResourcePool(num_gpus=0, num_cpus=1),
        monitor=monitor,
        seed=None,
        timeout=timeout,
        attempts=attempts,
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
    domain = {"x": 3}

    params_path, output_path, seed = await runner._write_input(
        pd.DataFrame({"x": [1]}), tmp_path, bounds=bounds, domain=domain
    )
    params = json.loads(params_path.read_text())
    command = runner._build_worker_command(params_path=params_path)

    assert params["model_params"]["categories"] == large_value
    assert params["fit_params"] == {"fit": True}
    assert params["gen_params"] == {"generate": True}
    assert params["bounds"] == bounds
    assert params["domain"] == domain
    assert params["output"] == str(output_path)
    assert params["seed"] == seed
    assert large_value not in command
    assert command[-1] == str(params_path)


@pytest.mark.asyncio
async def test_worker_input_has_a_positional_index(tmp_path: Path) -> None:
    data = pd.DataFrame({"x": [20, 10]}, index=pd.Index(["same", "same"], name="source"))

    params_path, _, _ = await _runner(tmp_path)._write_input(data, tmp_path)
    received = pd.read_parquet(json.loads(params_path.read_text())["input"])

    pd.testing.assert_frame_equal(received, data.reset_index(drop=True))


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
async def test_generator_process_succeeds(tmp_path: Path, monkeypatch) -> None:
    # Exercise the public flow entry point as well as the extracted worker runner.
    monkeypatch.setattr("privacypark.utils.random.RANDOM_SEED", 123)
    runner = SingleRunGenerator(
        module_name="module.generation",
        sample_df_path=tmp_path / "sample.csv",
        domain_path=tmp_path / "sample.csv.json",
        summary_path=tmp_path / "sample.domain.json",
        generator_config=Generator(model="builtin:head", name="head"),
        rep=0,
        synth_count=1,
        output_path=tmp_path / "out",
        resource_pool=ResourcePool(num_gpus=0, num_cpus=1),
    )
    source = pd.DataFrame({"x": [1, 2]})

    result = await runner.run_generator_process(source)

    pd.testing.assert_frame_equal(result.reset_index(drop=True), source.head(1))
    profile = json.loads(runner.profile_path.read_text())
    assert profile["seed"] == runner.effective_seed
    assert profile["run_id"] == runner.run_id


@pytest.mark.asyncio
async def test_passthrough_clamping_reaches_the_csv_and_profile(tmp_path: Path, mocker) -> None:
    model = "mostlyai:argn"
    sample_path = tmp_path / "sample.csv"
    domain_path = tmp_path / "sample.csv.json"
    sample_path.write_text("value,label\n10,a\n20,b\n30,c\n")
    domain_path.write_text('{"features": {"value": "continuous", "label": "nominal"}}')
    summary_path = write_domain_summary(sample_path, domain_path)
    runner = SingleRunGenerator(
        module_name="module.generation",
        sample_df_path=sample_path,
        domain_path=domain_path,
        summary_path=summary_path,
        generator_config=Generator(model=model, name="test"),
        rep=0,
        synth_count=3,
        output_path=tmp_path / "out",
        resource_pool=ResourcePool(num_gpus=0, num_cpus=1),
    )

    def run_attempt(_profile, *, scratch_dir, **_):
        WorkerTimings(phases={"fit": 1.5}, metadata={"epoch": 7}).write(scratch_dir / "timings.json")
        return pd.DataFrame({"passthrough_extra__value": [0.0, 20.0, 40.0], "passthrough__label": ["a", "b", "c"]})

    mocker.patch.object(runner.worker, "_run_attempt", side_effect=run_attempt)

    await runner.run()

    pd.testing.assert_frame_equal(
        pd.read_csv(runner.output_path / "sample.synthetic.csv"),
        pd.DataFrame({"value": [10, 20, 30], "label": ["a", "b", "c"]}),
    )
    profile = json.loads(runner.profile_path.read_text())
    assert profile["status"] == "succeeded"
    assert profile["phases"]["fit"] == 1.5
    assert profile["metadata"] == {
        "epoch": 7,
        "constant_columns": [],
        "rows_requested": 3,
        "rows_returned": 3,
        "passthrough_clamped_share": {"value": 2 / 3},
        "minmax_clamped_share": {},
        "passthrough_unknown_label_share": {"label": 0.0},
    }


@pytest.mark.asyncio
async def test_the_profile_records_rows_requested_and_returned(tmp_path: Path, mocker) -> None:
    full = pd.DataFrame({"x": [0.0, 1.0, 2.0], "label": ["a", "b", "a"]})
    runner = _sample_runner(tmp_path, full, full, "sdv:GaussianCopulaSynthesizer", synth_count=5)
    mocker.patch.object(
        runner.worker,
        "_run_attempt",
        side_effect=lambda _profile, *, scratch_dir, **_: pd.read_parquet(scratch_dir / "input.parquet").iloc[:2],
    )

    await runner.run()

    metadata = json.loads(runner.profile_path.read_text())["metadata"]
    assert (metadata["rows_requested"], metadata["rows_returned"]) == (5, 2)
    assert len(pd.read_csv(runner.output_path / "sample.synthetic.csv")) == 2


def _sample_runner(
    tmp_path: Path, dataset: pd.DataFrame, sample: pd.DataFrame, model: str, synth_count: int
) -> SingleRunGenerator:
    """Build a sample run with the full dataset's summary."""
    sample_path = tmp_path / "sample.csv"
    domain_path = tmp_path / "sample.csv.json"
    features = dict.fromkeys(["constant", "x", "age", "lab"], "continuous") | {"label": "nominal", "note": "nominal"}
    domain_path.write_text(json.dumps({"features": {column: features[column] for column in dataset}}))
    sample.to_csv(sample_path, index=False)
    summary_path = domain_summary_path(tmp_path, "sample")
    summary = domain_summary(dataset, DomainConfig.from_json_string(domain_path.read_text()))
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    return SingleRunGenerator(
        module_name="module.generation",
        sample_df_path=sample_path,
        domain_path=domain_path,
        summary_path=summary_path,
        generator_config=Generator(model=model, name="test"),
        rep=0,
        synth_count=synth_count,
        output_path=tmp_path / "out",
        resource_pool=ResourcePool(num_gpus=0, num_cpus=GeneratorRegistry.resolve_provider(model)[0].num_cpus),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "continuous"), [("privatepgm:aim", "kbin"), ("dpmm:mst", "minmax")])
async def test_constants_are_restored_after_generation(tmp_path: Path, mocker, model: str, continuous: str) -> None:
    full = pd.DataFrame({"constant": [7, 7, 7], "x": [0.0, 1.0, 2.0], "label": ["a", "b", "a"], "note": "fixed"})
    # "label" varies in the full dataset, so the generator must still model it.
    runner = _sample_runner(tmp_path, full, full.iloc[[0, 2]], model, synth_count=2)
    worker = mocker.patch.object(runner, "run_generator_process", side_effect=lambda data, **_: data)

    await runner.run()

    assert list(worker.call_args.args[0].columns) == [f"{continuous}__x", "nominal_as_ordinal_auto__label"]
    if continuous == "kbin":
        assert worker.call_args.kwargs["domain"] == {"kbin__x": 3, "nominal_as_ordinal_auto__label": 2}
    else:
        assert worker.call_args.kwargs["bounds"] == {
            "minmax__x": {"min": 0.0, "max": 1.0},
            "nominal_as_ordinal_auto__label": {"categories": [0, 1]},
        }
    output = pd.read_csv(runner.output_path / "sample.synthetic.csv")
    assert output.columns.tolist() == ["constant", "x", "label", "note"]
    assert output["constant"].tolist() == [7, 7]
    assert output["label"].tolist() == ["a", "a"]
    assert output["note"].tolist() == ["fixed", "fixed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["privatepgm:aim", "sdv:GaussianCopulaSynthesizer", "dpart:independent"])
async def test_restore_empty_columns(tmp_path: Path, mocker, model: str) -> None:
    full = pd.DataFrame(
        {
            "x": [0.0, 1.0, 2.0, 3.0],
            "lab": [5.0, None, None, None],
            "label": list("abab"),
            "note": ["p", None, None, None],
        }
    )
    runner = _sample_runner(tmp_path, full, full.iloc[1:], model, synth_count=4)
    rows = [0, 1, 2, 0]
    worker = mocker.patch.object(
        runner, "run_generator_process", side_effect=lambda data, **_: data.iloc[rows].reset_index(drop=True)
    )

    await runner.run()

    assert [column.split("__")[1] for column in worker.call_args.args[0].columns] == ["x", "label"]
    if model.startswith("dpart:"):
        assert worker.call_args.kwargs["bounds"] == {
            "kbin__x": {"categories": list(range(4))},
            "nominal_as_ordinal_auto__label": {"categories": [0, 1]},
        }
    output = pd.read_csv(runner.output_path / "sample.synthetic.csv")
    assert output.columns.tolist() == ["x", "lab", "label", "note"]
    assert output[["lab", "note"]].isna().all().all()


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["sdv:GaussianCopulaSynthesizer", "mostlyai:argn", "privatepgm:aim"])
async def test_output_matches_population_precision(tmp_path: Path, mocker, model: str) -> None:
    full = pd.DataFrame({"age": [20, 30, None, 50, 61], "lab": [1.5, 2.25, 3.0, 4.75, 5.5], "label": list("ababa")})
    runner = _sample_runner(tmp_path, full, full.iloc[:3], model, synth_count=3)

    def generate(data: pd.DataFrame, **_) -> pd.DataFrame:
        data = data.reset_index(drop=True)
        shifted = [column for column in data if column.startswith(("minmax__", "passthrough_extra__"))]
        return data.assign(**{column: data[column] + 1e-3 for column in shifted})

    mocker.patch.object(runner, "run_generator_process", side_effect=generate)

    await runner.run()

    output = pd.read_csv(runner.output_path / "sample.synthetic.csv", dtype={"age": str})
    # Missing ages make pandas read the sample as floats, but the full dataset's ages are whole numbers.
    assert output["age"].isna().tolist() == [False, False, True]
    assert not output["age"].str.contains(".", regex=False).any()
    np.testing.assert_allclose(output["lab"], output["lab"].round(2))


@pytest.mark.asyncio
@pytest.mark.parametrize("labels", [["a", "a", "a"], ["a", None, None]])
async def test_single_column_input(tmp_path: Path, mocker, labels: list[str | None]) -> None:
    full = pd.DataFrame({"label": labels, "x": [0.0, 1.0, 2.0]})
    sample = full.iloc[1:]
    runner = _sample_runner(tmp_path, full, sample, "dpart:independent", synth_count=2)
    worker = mocker.patch.object(runner, "run_generator_process", side_effect=lambda data, **_: data)

    await runner.run()

    assert list(worker.call_args.args[0].columns) == ["kbin__x"]
    assert worker.call_args.kwargs["bounds"] == {"kbin__x": {"categories": list(range(3))}}
    output = pd.read_csv(runner.output_path / "sample.synthetic.csv")
    assert output.columns.tolist() == ["label", "x"]
    assert output["label"].fillna("missing").tolist() == sample["label"].fillna("missing").tolist()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "labels", [["1", "2", "X"], ["001", "002", "003"], ["true", "false", "true"], ["é", "001", "漢"]]
)
async def test_summary_preserves_text_labels(tmp_path: Path, mocker, labels: list[str]) -> None:
    full = pd.DataFrame({"x": [0.0, 1.0, 2.0], "label": labels})
    runner = _sample_runner(tmp_path, full, full.iloc[:2], "privatepgm:aim", synth_count=2)
    mocker.patch.object(runner, "run_generator_process", side_effect=lambda data, **_: data)

    await runner.run()

    assert (
        pd.read_csv(runner.output_path / "sample.synthetic.csv", dtype={"label": str})["label"].tolist() == labels[:2]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["builtin:resample", "dpmm:mst"])
async def test_all_constant_data_skips_generator(tmp_path: Path, mocker, model: str) -> None:
    full = pd.DataFrame({"constant": [7, 7], "label": ["a", "a"]})
    runner = _sample_runner(tmp_path, full, full, model, synth_count=3)
    worker = mocker.patch.object(runner, "run_generator_process")

    await runner.run()

    worker.assert_not_called()
    pd.testing.assert_frame_equal(
        pd.read_csv(runner.output_path / "sample.synthetic.csv"),
        pd.DataFrame({"constant": [7, 7, 7], "label": ["a", "a", "a"]}),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("count", "constant"), [(0, False), (3, True)])
async def test_skipped_generation_retains_profile_metadata(tmp_path: Path, mocker, count, constant) -> None:
    full = pd.DataFrame({"constant": [7, 7], "label": ["a", "a" if constant else "b"]})
    runner = _sample_runner(tmp_path, full, full, "builtin:resample", synth_count=count)
    worker = mocker.patch.object(runner, "run_generator_process")

    await runner.run()

    worker.assert_not_called()
    profile = json.loads(runner.profile_path.read_text())
    assert profile["status"] == "succeeded"
    assert profile["metadata"]["rows_requested"] == count
    assert profile["metadata"]["rows_returned"] == count
    excluded = {column.split("__")[1] for column in profile["metadata"]["constant_columns"]}
    assert excluded == ({"constant", "label"} if constant else {"constant"})


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_decode", [False, True])
async def test_cached_encoded_result_retains_profile_metadata(tmp_path: Path, mocker, fail_decode) -> None:
    full = pd.DataFrame({"x": [1.0, 2.0], "label": ["a", "b"]})
    runner = _sample_runner(tmp_path, full, full, "builtin:resample", synth_count=2)
    encoded, _ = transform_data(
        full,
        DomainConfig.from_json_string(runner.domain_path.read_text()),
        runner.provider_config.nominal_encoder,
        runner.provider_config.continuous_encoder,
        runner.effective_seed,
        summary=json.loads(runner.summary_path.read_text()),
    )
    runner.output_path.mkdir(parents=True, exist_ok=True)
    encoded.to_parquet(runner.output_path / "sample.encoded.parquet")
    RunProfile(
        run_id=runner.run_id,
        generator="test",
        model="builtin:resample",
        repetition=0,
        sample="sample",
        status="succeeded",
        outcome="success",
        phases={"fit": 1.5},
        metadata={"epoch": 7},
    ).write(runner.profile_path)
    worker = mocker.patch.object(runner, "run_generator_process")
    if fail_decode:
        decode = mocker.patch(
            "privacypark.generators.flow.inverse_transform_data", side_effect=ValueError("decode failed")
        )
        with pytest.raises(ValueError, match="decode failed"):
            await runner.run()
    else:
        await runner.run()

    worker.assert_not_called()
    profile = json.loads(runner.profile_path.read_text())
    assert profile["status"] == ("failed" if fail_decode else "succeeded")
    assert profile["phases"]["fit"] == 1.5
    assert profile["metadata"]["epoch"] == 7
    assert profile["metadata"]["rows_requested"] == 2
    assert profile["metadata"]["rows_returned"] == 2
    if fail_decode:
        mocker.stop(decode)
        await runner.run()
        recovered = json.loads(runner.profile_path.read_text())
        assert recovered["status"] == "succeeded"
        assert recovered["outcome"] == "success"
        assert recovered["error"] is None
        assert recovered["phases"]["fit"] == 1.5
        assert recovered["metadata"]["epoch"] == 7


@pytest.mark.asyncio
async def test_a_queued_run_encodes_its_sample_only_once_resources_are_free(tmp_path: Path, mocker) -> None:
    full = pd.DataFrame({"x": [0.0, 1.0, 2.0], "label": ["a", "b", "a"]})
    runner = _sample_runner(tmp_path, full, full, "builtin:resample", synth_count=2)
    mocker.patch.object(runner, "run_generator_process", side_effect=lambda data, **_: data)
    encode = mocker.patch("privacypark.generators.flow.transform_data", wraps=transform_data)
    monitor = runner.monitor = RuntimeMonitor()
    registered = asyncio.Event()
    register = monitor.register_process

    def on_register(**kwargs):
        register(**kwargs)
        registered.set()

    mocker.patch.object(monitor, "register_process", side_effect=on_register)
    async with runner.resource_pool.acquire(run_id="blocker"):
        task = asyncio.create_task(runner.run())
        await asyncio.wait_for(registered.wait(), timeout=5)
        assert [request.run_id for request in runner.resource_pool.snapshot().queue] == [runner.run_id]
        encode.assert_not_called()
    await task

    encode.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("starts_worker", [False, True])
@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("attempts", [1, 2])
async def test_reservation_records_pipeline_outcome(
    tmp_path: Path, mocker, starts_worker: bool, fails: bool, attempts: int
) -> None:
    runner = _runner(tmp_path, attempts=attempts)
    data = pd.DataFrame({"x": [1]})
    results = [GeneratorProcessError("killed", -signal.SIGKILL)] * (attempts - 1) + [data]
    mocker.patch.object(runner, "_run_attempt", side_effect=results)
    mocker.patch.object(worker_runner, "RETRY_DELAY", 0)

    async def run() -> None:
        async with runner.reserve():
            if starts_worker:
                await runner.run_generator_process(data)
            if fails:
                raise ValueError("preparation or decoding failed")

    if fails:
        with pytest.raises(ValueError, match="preparation or decoding failed"):
            await run()
    else:
        await run()

    profile = json.loads(runner.profile_path.read_text())
    assert profile["status"] == ("failed" if fails else "succeeded")
    assert profile["error"] == ("ValueError: preparation or decoding failed" if fails else None)
    assert profile["attempt"] == (attempts if starts_worker else 1)
    assert runner._held is None
    assert not runner.resource_pool.snapshot().assigned


@pytest.mark.asyncio
async def test_a_successful_run_writes_its_timing_profile(tmp_path: Path) -> None:
    runner = _runner(tmp_path)

    await runner.run_generator_process(pd.DataFrame({"x": [1, 2]}))

    profile = json.loads((tmp_path / "out" / "sample.profile.json").read_text())
    assert profile["status"] == "succeeded"
    assert profile["outcome"] == "success"
    assert profile["return_code"] == 0
    assert profile["attempt"] == 1
    assert profile["error"] is None
    assert profile["worker_log"] == str(runner.worker_log_path)
    assert profile["generator"] == "head"
    assert profile["model"] == "builtin:head"
    assert profile["max_rss_mb"] > 0
    for name in ("queue_wait", "startup", "import", "fit", "generate", "process"):
        assert profile["phases"][name] >= 0, name
    assert profile["phases"]["process"] > profile["phases"]["fit"] + profile["phases"]["generate"]


@pytest.mark.asyncio
async def test_a_failed_run_still_writes_its_timing_profile(tmp_path: Path, mocker) -> None:
    model_name = "missing_" + "x" * 600 + "\nsecond line with unicode café"
    runner = _runner(tmp_path, generator=Generator(model=f"builtin:{model_name}", name="missing"))
    write_profile = mocker.spy(RunProfile, "write")

    with pytest.raises(GeneratorProcessError):
        await runner.run_generator_process(pd.DataFrame({"x": [1]}))

    profile = json.loads((tmp_path / "out" / "sample.profile.json").read_text())
    assert profile["status"] == "failed"
    assert profile["outcome"] == "error"
    assert profile["return_code"] != 0
    assert profile["error"] == f"ModelNotFoundError: Model not found: {model_name}"
    assert profile["worker_log"] == str(runner.worker_log_path)
    worker_log = runner.worker_log_path.read_text()
    assert "Traceback (most recent call last):" in worker_log
    assert profile["error"] in worker_log
    assert profile["phases"]["process"] > 0
    assert profile["phases"]["fit"] >= 0  # the phase that raised still reports how long it ran
    assert write_profile.call_count == 1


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


def _read(*lines: str) -> OutputReader:
    reader = OutputReader("test", "stderr", mark_prefix=WORKER_LOG_PREFIX)
    for line in lines:
        reader._add_line(line)
    return reader


async def test_cancellation_while_queued_writes_profile_only(tmp_path: Path, mocker) -> None:
    monitor = RuntimeMonitor()
    runner = _runner(tmp_path, monitor=monitor)
    registered = asyncio.Event()
    register = monitor.register_process

    def on_register(**kwargs):
        register(**kwargs)
        registered.set()

    mocker.patch.object(monitor, "register_process", side_effect=on_register)
    start_process = mocker.spy(runner, "_start_process")
    write_profile = mocker.spy(RunProfile, "write")
    async with runner.resource_pool.acquire(run_id="blocker"):
        task = asyncio.create_task(runner.run_generator_process(pd.DataFrame({"x": [1]})))
        try:
            await asyncio.wait_for(registered.wait(), timeout=5)
            assert [request.run_id for request in runner.resource_pool.snapshot().queue] == [runner.run_id]
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert not runner.resource_pool.snapshot().queue

    start_process.assert_not_called()
    assert write_profile.call_count == 1
    profile = json.loads(runner.profile_path.read_text())
    assert profile["status"] == profile["outcome"] == "cancelled"
    assert profile["process_id"] is None
    assert profile["phases"] == {}
    assert not runner.resource_pool.snapshot().assigned
    (record,) = monitor.snapshot().processes
    assert record.status == "failed"
    assert record.error == "cancelled"


async def test_monitor_failure_after_acquisition_releases_resources(tmp_path: Path, mocker) -> None:
    monitor = RuntimeMonitor()
    runner = _runner(tmp_path, monitor=monitor)
    start = mocker.spy(runner, "_start_process")

    def fail_when_ready(*, run_id: str) -> None:
        assert runner.resource_pool.snapshot().assigned[0].run_id == run_id
        raise RuntimeError("monitor unavailable")

    mocker.patch.object(monitor, "mark_resources_ready", side_effect=fail_when_ready)
    with pytest.raises(RuntimeError, match="monitor unavailable"):
        await runner.run_generator_process(pd.DataFrame({"x": [1]}))

    start.assert_not_called()
    assert not runner.resource_pool.snapshot().assigned
    assert runner.resource_pool.snapshot().cpu_slots == (None,)
    assert json.loads(runner.profile_path.read_text())["status"] == "failed"
    (record,) = monitor.snapshot().processes
    assert record.status == "failed"


async def test_monitor_failure_after_spawn_terminates_the_worker(tmp_path: Path, mocker) -> None:
    monitor = RuntimeMonitor()
    runner = _runner(tmp_path, monitor=monitor)
    start = mocker.spy(runner, "_start_process")
    mocker.patch.object(runner, "_build_worker_command", return_value=["sleep", "30"])
    mocker.patch.object(monitor, "mark_process_started", side_effect=RuntimeError("monitor unavailable"))

    try:
        with pytest.raises(RuntimeError, match="monitor unavailable"):
            await runner.run_generator_process(pd.DataFrame({"x": [1]}))

        process = start.spy_return
        assert process.returncode is not None
        assert not runner.resource_pool.snapshot().assigned
        assert runner.resource_pool.snapshot().cpu_slots == (None,)
        profile = json.loads(runner.profile_path.read_text())
        assert profile["status"] == "failed"
        assert profile["process_id"] == process.pid
    finally:
        if start.spy_return is not None:
            await worker_runner.terminate_process(start.spy_return)


@pytest.mark.asyncio
async def test_killed_worker_is_reported_as_killed(tmp_path: Path) -> None:
    """A worker killed by a signal prints no traceback, so name the signal instead.

    Without this, the OOM killer's victims are reported through whatever noise the
    library happened to write to stderr while importing -- usually an unrelated warning.
    """
    runner = _runner(tmp_path)

    with pytest.raises(GeneratorProcessError) as exc_info:
        await runner._load_result(
            tmp_path / "missing.parquet", -signal.SIGKILL, _read(), _read("harmless import warning")
        )

    assert "SIGKILL" in str(exc_info.value)
    assert "out-of-memory" in str(exc_info.value)
    assert "harmless import warning" not in str(exc_info.value)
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
async def test_worker_that_never_finishes_is_stopped(tmp_path: Path, caplog) -> None:
    runner = _runner(tmp_path, timeout=1)
    process = await asyncio.create_subprocess_exec(
        "sleep",
        "30",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )

    with caplog.at_level(logging.ERROR), pytest.raises(GeneratorProcessError, match="did not finish within 1s") as exc:
        await runner._run_until_timeout(process)

    assert exc.value.outcome == "timeout"
    assert process.returncode is not None

    cancelled = [record for record in caplog.records if "Cancelled" in record.getMessage()]
    assert len(cancelled) == 1
    assert cancelled[0].exc_info is None
    assert "did not finish within 1s" in cancelled[0].getMessage()


class TestMarginalsSurviveTheRoundTrip:
    @staticmethod
    def _round_trip(df: pd.DataFrame, domain, nominal: str, continuous: str) -> pd.DataFrame:
        from privacypark.generators.builtin.models import IndHistModel
        from privacypark.generators.preprocessing import inverse_transform_data

        encoded, processor = encode(df, domain, nominal, continuous)
        model = IndHistModel()
        model.fit(encoded)
        np.random.seed(20240607)  # noqa: NPY002 - pandas' Series.sample reads the global generator
        return inverse_transform_data(model.sample(4000), processor)

    @pytest.mark.parametrize(
        ("nominal", "continuous"),
        [("passthrough", "passthrough"), ("OrdinalEncoder", "minmax"), ("OrdinalEncoder", "kbin")],
    )
    def test_each_category_keeps_its_share(self, nominal: str, continuous: str) -> None:
        from privacypark.datatypes import DomainConfig

        rng = np.random.default_rng(0)
        labels = ["White", "Black", "Asian", "Hispanic"]
        df = pd.DataFrame(
            {
                "race": rng.choice(labels, 4000, p=[0.55, 0.25, 0.15, 0.05]),
                "age": rng.integers(18, 90, 4000).astype(float),
            }
        )
        domain = DomainConfig.from_dict(
            {"features": {"race": "nominal", "age": "continuous"}, "preprocessing": {"continuous_binning": 8}}
        )

        synthetic = self._round_trip(df, domain, nominal, continuous)

        source_shares = df["race"].value_counts(normalize=True)
        synthetic_shares = synthetic["race"].value_counts(normalize=True)
        for label in labels:
            assert abs(synthetic_shares.get(label, 0.0) - source_shares[label]) < 0.03, label

    @pytest.mark.parametrize("continuous", ["minmax", "kbin", "passthrough"])
    def test_a_continuous_column_keeps_its_centre_and_spread(self, continuous: str) -> None:
        from privacypark.datatypes import DomainConfig

        rng = np.random.default_rng(1)
        df = pd.DataFrame({"bmi": rng.normal(27.0, 4.0, 4000), "sex": rng.choice(["M", "F"], 4000)})
        domain = DomainConfig.from_dict(
            {"features": {"bmi": "continuous", "sex": "nominal"}, "preprocessing": {"continuous_binning": 32}}
        )

        synthetic = self._round_trip(df, domain, "passthrough", continuous)

        # Binning quantises to 32 bins, so allow a bin's width either way
        width = (df["bmi"].max() - df["bmi"].min()) / 32
        assert abs(synthetic["bmi"].mean() - df["bmi"].mean()) < width + 0.5
        assert abs(synthetic["bmi"].std() - df["bmi"].std()) < width + 0.5


def _environment(tmp_path: Path, seed: int | None = None, **config: object) -> dict[str, str]:
    """Build a worker environment, optionally overriding fields of the provider config."""
    runner = _runner(tmp_path)
    if config:
        runner.provider_config = replace(runner.provider_config, **config)
    return runner._worker_environment(seed, scratch=tmp_path)


class TestTheWorkerEnvironment:
    def test_a_configured_seed_wins_over_the_environment(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setenv("PYTHONHASHSEED", "random")  # as several CI runners export

        assert _environment(tmp_path, seed=12345)["PYTHONHASHSEED"] == "12345"

    @pytest.mark.parametrize("seed", [7, None])
    def test_every_run_pins_every_thread_variable(self, tmp_path: Path, monkeypatch, seed) -> None:
        monkeypatch.setenv("OMP_NUM_THREADS", "64")
        monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "64")

        environment = _environment(tmp_path, seed=seed)

        for variable in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "LOKY_MAX_CPU_COUNT",
        ):
            assert environment[variable] == "1", variable

    def test_it_follows_the_cpus_the_provider_reserves(self, tmp_path: Path) -> None:
        environment = _environment(tmp_path, seed=7, num_cpus=4.0)

        assert (environment["OMP_NUM_THREADS"], environment["LOKY_MAX_CPU_COUNT"]) == ("4", "4")

    def test_without_a_seed_the_hash_seed_is_left_alone(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setenv("PYTHONHASHSEED", "random")
        monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)

        environment = _environment(tmp_path)

        assert environment["PYTHONHASHSEED"] == "random"
        assert "CUBLAS_WORKSPACE_CONFIG" not in environment

    def test_a_deliberate_cublas_configuration_is_kept(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")  # as deterministic as the default

        assert _environment(tmp_path, seed=1)["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"

    def test_inherited_framework_variables_do_not_reach_the_worker(self, tmp_path: Path, monkeypatch) -> None:
        polluted = ("XLA_FLAGS", "TF_CPP_MIN_LOG_LEVEL", "CUDA_LAUNCH_BLOCKING", "MKL_DEBUG_CPU_TYPE")
        for variable in polluted:
            monkeypatch.setenv(variable, "inherited junk")

        environment = _environment(tmp_path)

        assert not [variable for variable in polluted if variable in environment]

    def test_provider_variables_are_applied_and_xla_flags_merge(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setattr("privacypark.utils.random.STRICT_DETERMINISM", True)

        environment = _environment(
            tmp_path,
            env_vars={"TF_CPP_MIN_LOG_LEVEL": "3"},
            cpu_env_vars={"XLA_FLAGS": "--from-cpu-config"},
            deterministic_env_vars={"XLA_FLAGS": "--from-deterministic-config"},
        )

        assert environment["TF_CPP_MIN_LOG_LEVEL"] == "3"
        assert environment["XLA_FLAGS"] == "--from-cpu-config --from-deterministic-config"

    def test_the_scratch_placeholder_expands_to_the_shared_directory(self, tmp_path: Path) -> None:
        environment = _environment(tmp_path, cpu_env_vars={"JAX_COMPILATION_CACHE_DIR": "{scratch}/jax"})

        assert environment["JAX_COMPILATION_CACHE_DIR"] == f"{tmp_path}/jax"

    def _gpu_runner(self, tmp_path: Path, share: float) -> WorkerRunner:
        runner = _runner(tmp_path)
        runner.resource_pool = ResourcePool(num_gpus=1, num_cpus=1)
        runner.provider_config = replace(runner.provider_config, num_gpus=share, cpu_env_vars={"XLA_FLAGS": "--cpu"})
        return runner

    def test_a_gpu_run_skips_cpu_variables_and_caps_its_memory_share(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        runner = self._gpu_runner(tmp_path, share=0.5)

        environment = runner._worker_environment(None, scratch=tmp_path)

        assert "XLA_FLAGS" not in environment
        assert environment["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
        assert environment["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.5"
        assert environment["PRIVACYPARK_GPU_MEMORY_FRACTION"] == "0.5"

    def test_a_full_gpu_share_is_not_capped(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        runner = self._gpu_runner(tmp_path, share=1.0)

        environment = runner._worker_environment(None, scratch=tmp_path)

        assert "XLA_PYTHON_CLIENT_MEM_FRACTION" not in environment
        assert "PRIVACYPARK_GPU_MEMORY_FRACTION" not in environment


def test_a_previous_worker_log_and_profile_are_kept_not_deleted(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    runner.worker_log_path.write_text("previous attempt")
    runner.profile_path.write_text("{}")

    log_path = runner._rotate_worker_log()

    assert log_path == runner.worker_log_path
    assert not log_path.exists()
    assert not runner.profile_path.exists()
    (kept,) = log_path.parent.glob("*.worker.log.*")
    assert kept.read_text() == "previous attempt"
    (kept,) = log_path.parent.glob("*.profile.json.*")
    assert kept.read_text() == "{}"


class TestRetries:
    @pytest.fixture(autouse=True)
    def _no_delay(self, monkeypatch) -> None:
        monkeypatch.setattr(worker_runner, "RETRY_DELAY", 0.0)

    @staticmethod
    async def _generate(runner: WorkerRunner, mocker, *outcomes: GeneratorProcessError | pd.DataFrame):
        mocker.patch.object(runner, "_start_process", return_value=SimpleNamespace(pid=4321, returncode=0))
        waited = mocker.patch.object(
            runner,
            "_run_until_timeout",
            side_effect=[
                outcome if isinstance(outcome, GeneratorProcessError) else (0, _read(), _read()) for outcome in outcomes
            ],
        )
        mocker.patch.object(runner, "_load_result", side_effect=[o for o in outcomes if isinstance(o, pd.DataFrame)])
        acquire = mocker.spy(runner.resource_pool, "acquire")
        result = await runner.run_generator_process(pd.DataFrame({"x": [1]}))
        return SimpleNamespace(attempts=waited.call_count, acquisitions=acquire.call_count), result

    @pytest.mark.asyncio
    async def test_a_killed_worker_is_started_again(self, tmp_path: Path, mocker) -> None:
        killed = GeneratorProcessError("killed", -signal.SIGKILL)
        generated = pd.DataFrame({"x": [2]})
        runner = _runner(tmp_path, attempts=3)

        run, result = await self._generate(runner, mocker, killed, killed, generated)

        assert run.attempts == 3
        assert json.loads(runner.profile_path.read_text())["attempt"] == 3
        pd.testing.assert_frame_equal(result, generated)

    @pytest.mark.asyncio
    async def test_restarted_worker_keeps_resources(self, tmp_path: Path, mocker) -> None:
        killed = GeneratorProcessError("killed", -signal.SIGKILL)

        run, _ = await self._generate(_runner(tmp_path, attempts=3), mocker, killed, killed, pd.DataFrame({"x": [2]}))

        assert run.acquisitions == 1

    @pytest.mark.asyncio
    async def test_restarted_worker_discards_the_previous_attempts_profile_data(self, tmp_path: Path, mocker) -> None:
        killed = GeneratorProcessError("killed", -signal.SIGKILL)
        stale = WorkerTimings(max_rss_mb=123.0, metadata={"stale": True})
        mocker.patch.object(WorkerTimings, "read", side_effect=[stale, None])
        runner = _runner(tmp_path, attempts=2)

        await self._generate(runner, mocker, killed, pd.DataFrame({"x": [2]}))

        profile = json.loads(runner.profile_path.read_text())
        assert profile["attempt"] == 2
        assert profile["max_rss_mb"] is None
        assert profile["metadata"] == {}
        assert profile["error"] is None

    @pytest.mark.asyncio
    async def test_restart_visible_in_monitor(self, tmp_path: Path, mocker) -> None:
        monitor = RuntimeMonitor()
        killed = GeneratorProcessError("killed", -signal.SIGKILL)

        await self._generate(_runner(tmp_path, attempts=2, monitor=monitor), mocker, killed, pd.DataFrame({"x": [2]}))

        (record,) = monitor.snapshot().processes
        assert record.status == "succeeded"
        assert record.attempt == 2

    @pytest.mark.asyncio
    async def test_a_timed_out_worker_is_started_again(self, tmp_path: Path, mocker) -> None:
        timed_out = GeneratorProcessError("timeout", -signal.SIGKILL, outcome="timeout")

        run, _ = await self._generate(_runner(tmp_path, attempts=2), mocker, timed_out, pd.DataFrame({"x": [2]}))

        assert run.attempts == 2

    @pytest.mark.asyncio
    async def test_a_python_error_is_not_started_again(self, tmp_path: Path, mocker) -> None:
        with pytest.raises(GeneratorProcessError, match="Model not found"):
            await self._generate(_runner(tmp_path, attempts=3), mocker, GeneratorProcessError("Model not found", 1))

    @pytest.mark.asyncio
    async def test_attempts_are_limited(self, tmp_path: Path, mocker) -> None:
        killed = GeneratorProcessError("killed", -signal.SIGKILL)
        write_profile = mocker.spy(RunProfile, "write")

        with pytest.raises(GeneratorProcessError, match="killed"):
            await self._generate(_runner(tmp_path, attempts=2), mocker, killed, killed, killed)

        assert write_profile.call_count == 2

    @pytest.mark.parametrize("legacy_profile", [False, True])
    async def test_restart_respects_persisted_attempt_budget(self, tmp_path: Path, mocker, legacy_profile: bool) -> None:
        timeout = GeneratorProcessError("timeout", -signal.SIGKILL, outcome="timeout")
        runner = _runner(tmp_path)
        with pytest.raises(GeneratorProcessError, match="timeout"):
            await self._generate(runner, mocker, timeout)

        if legacy_profile:
            (runner.profile_path.parent / "sample.attempt-1.chk").unlink()
        previous = runner.profile_path.read_bytes()
        restarted = _runner(tmp_path)
        start = mocker.spy(restarted, "_run_attempt")
        with pytest.raises(worker_runner.AttemptsExhaustedError, match="All 1 worker attempts"):
            await self._generate(restarted, mocker)
        start.assert_not_called()
        assert runner.profile_path.read_bytes() == previous

        run, _ = await self._generate(_runner(tmp_path, attempts=2), mocker, pd.DataFrame({"x": [2]}))
        assert run.attempts == 1
        assert json.loads(runner.profile_path.read_text())["attempt"] == 2

    async def test_cancellation_during_retry_delay_records_no_stale_worker_data(self, tmp_path: Path, mocker) -> None:
        monitor = RuntimeMonitor()
        runner = _runner(tmp_path, attempts=2, monitor=monitor)
        restarting = asyncio.Event()
        mark_restarting = monitor.mark_process_restarting

        def on_restart(**kwargs):
            mark_restarting(**kwargs)
            restarting.set()

        mocker.patch.object(monitor, "mark_process_restarting", side_effect=on_restart)
        mocker.patch.object(worker_runner, "RETRY_DELAY", 3600.0)
        mocker.patch.object(
            WorkerTimings, "read", return_value=WorkerTimings(max_rss_mb=123.0, metadata={"stale": True})
        )
        write_profile = mocker.spy(RunProfile, "write")
        task = asyncio.create_task(self._generate(runner, mocker, GeneratorProcessError("killed", -signal.SIGKILL)))
        try:
            await asyncio.wait_for(restarting.wait(), timeout=5)
            assert runner.resource_pool.snapshot().assigned  # Resources stay held during backoff.
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        profile = json.loads(runner.profile_path.read_text())
        assert write_profile.call_count == 2
        assert profile["status"] == profile["outcome"] == "cancelled"
        assert profile["attempt"] == 2
        assert profile["process_id"] is None
        assert profile["max_rss_mb"] is None
        assert profile["metadata"] == {}
        assert set(profile["phases"]) == {"queue_wait"}
        assert not runner.resource_pool.snapshot().assigned
        (record,) = monitor.snapshot().processes
        assert record.status == "failed"
        assert record.error == "cancelled"


def test_generator_timeout_overrides_workflow_timeout(tmp_path: Path) -> None:
    from privacypark.datatypes.workflow import GenerationModule, Modules, WorkflowConfig
    from privacypark.generators.flow import GeneratorFlow

    out = tmp_path / "out"
    (out / "rep=0").mkdir(parents=True)
    (out / "rep=0" / "alpha.sample.csv").write_text("x\n1\n")
    (out / "rep=0" / "alpha.sample.csv.json").write_text("{}")
    cfg = WorkflowConfig(modules=Modules(generation=GenerationModule(output_path=str(out), reps=1)))
    flow = GeneratorFlow("module.generation", cfg, ui=None)
    generator = Generator(model="builtin:head", name="g", timeout=5)

    (runner,) = flow._build_runners(generator, flow._find_samples(), tmp_path)

    assert runner.timeout == 5
    assert flow.timeout == 3600  # other generators keep the workflow-wide value


@pytest.mark.parametrize(
    ("return_code", "outcome"),
    [(-signal.SIGABRT, "abort"), (-signal.SIGKILL, "killed"), (1, "error"), (None, "error")],
)
def test_failed_runs_are_classified_by_their_exit_code(return_code, outcome) -> None:
    from privacypark.generators.worker_runner import _failure_outcome

    assert _failure_outcome(return_code) == outcome


def test_worker_metadata_reaches_profile(tmp_path: Path) -> None:
    from privacypark.generators.profiling import RunProfile, WorkerTimings

    timings = WorkerTimings(metadata={"effective_delta": 2e-6})
    timings.write(tmp_path / "timings.json")
    profile = RunProfile(run_id="run", generator="g", model="m", repetition=0, sample="s")

    read_back = WorkerTimings.read(tmp_path / "timings.json")
    profile.merge_worker(read_back, spawned_at=None)
    profile.write(tmp_path / "profile.json")

    assert json.loads((tmp_path / "profile.json").read_text())["metadata"] == {"effective_delta": 2e-6}


def test_worker_caps_torch_memory_to_granted_share(monkeypatch) -> None:
    fractions: list[float] = []
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, set_per_process_memory_fraction=fractions.append)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setenv("PRIVACYPARK_GPU_MEMORY_FRACTION", "0.5")

    _cap_torch_gpu_memory()

    assert fractions == [0.5]


def _marked(message: str, *, level: int = logging.WARNING, **fields: object) -> str:
    """Build the line a worker writes for one of its own records."""
    record = logging.LogRecord("privacypark.generators.actors.base", level, __file__, 1, message, None, None)
    for name, value in fields.items():
        setattr(record, name, value)
    return MarkedRecordFormatter().format(record)


class TestWorkerWarningReachesUser:
    def test_marked_lines_warn_and_unmarked_lines_stay_quiet(self, tmp_path: Path, caplog) -> None:
        runner = _runner(tmp_path)
        marked = _marked("seed was ignored")

        with caplog.at_level(logging.WARNING), pytest.raises(FileNotFoundError):  # no output parquet
            asyncio.run(runner._load_result(tmp_path / "absent.parquet", 0, _read(), _read(marked, "vendor noise")))

        assert "seed was ignored" in caplog.text
        assert "[head]" in caplog.text
        assert "vendor noise" not in caplog.text

    def test_the_record_keeps_its_level_and_origin(self, tmp_path: Path, caplog) -> None:
        runner = _runner(tmp_path)
        marked = _marked("cuda is unavailable", level=logging.ERROR)

        with caplog.at_level(logging.WARNING), pytest.raises(FileNotFoundError):
            asyncio.run(runner._load_result(tmp_path / "absent.parquet", 0, _read(), _read(marked)))

        (record,) = [r for r in caplog.records if "cuda is unavailable" in r.getMessage()]
        assert record.levelno == logging.ERROR
        assert record.name == "privacypark.generators.actors.base"

    def test_a_message_starting_with_a_level_name_is_not_eaten(self, tmp_path: Path, caplog) -> None:
        runner = _runner(tmp_path)
        marked = _marked("WARNING signs were present in the input")

        with caplog.at_level(logging.WARNING), pytest.raises(FileNotFoundError):
            asyncio.run(runner._load_result(tmp_path / "absent.parquet", 0, _read(), _read(marked)))

        assert "WARNING signs were present in the input" in caplog.text

    def test_a_multi_line_message_survives_as_one_record(self, tmp_path: Path, caplog) -> None:
        runner = _runner(tmp_path)
        marked = _marked("fitting failed\n  because the domain is empty")

        with caplog.at_level(logging.WARNING), pytest.raises(FileNotFoundError):
            asyncio.run(runner._load_result(tmp_path / "absent.parquet", 0, _read(), _read(marked)))

        assert "\n" not in marked  # the parent's reader splits on newlines, so the payload must not contain any
        assert "because the domain is empty" in caplog.text

    def test_a_traceback_reaches_the_parent(self, tmp_path: Path, caplog) -> None:
        runner = _runner(tmp_path)
        marked = _marked("generation failed", exc_info=(ValueError, ValueError("no columns left"), None))

        with caplog.at_level(logging.WARNING), pytest.raises(FileNotFoundError):
            asyncio.run(runner._load_result(tmp_path / "absent.parquet", 0, _read(), _read(marked)))

        assert "no columns left" in caplog.text

    def test_an_info_record_stays_in_the_worker_log(self, tmp_path: Path, caplog) -> None:
        runner = _runner(tmp_path)
        marked = _marked("loading the model", level=logging.INFO)

        with caplog.at_level(logging.INFO), pytest.raises(FileNotFoundError):
            asyncio.run(runner._load_result(tmp_path / "absent.parquet", 0, _read(), _read(marked)))

        assert "loading the model" not in caplog.text

    def test_a_mangled_payload_is_still_reported(self, tmp_path: Path, caplog) -> None:
        runner = _runner(tmp_path)

        with caplog.at_level(logging.WARNING), pytest.raises(FileNotFoundError):
            asyncio.run(
                runner._load_result(
                    tmp_path / "absent.parquet", 0, _read(), _read(f'{WORKER_LOG_PREFIX} {{"msg": "truncated')
                )
            )

        assert "truncated" in caplog.text


def test_a_repetition_with_no_samples_is_reported(tmp_path: Path) -> None:
    from privacypark.datatypes.workflow import structure_workflow_config
    from privacypark.generators.flow import GeneratorFlow, MissingSamplesError

    config = structure_workflow_config(
        {
            "settings": {"seed": 1, "num_gpus": 0, "num_cpus": 1},
            "generators": {"hist": {"model": "builtin:indhist"}},
            "modules": {"generation": {"output_path": str(tmp_path / "out"), "reps": 1}},
        }
    )
    (tmp_path / "out" / "rep=0").mkdir(parents=True)
    flow = GeneratorFlow("modules.generation", config, None)

    with pytest.raises(MissingSamplesError, match="nothing to generate from") as caught:
        flow._find_samples()

    assert ".symlinks.chk" in str(caught.value)
