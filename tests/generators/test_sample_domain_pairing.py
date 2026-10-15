"""Sample/domain pairing is keyed by dataset stem and survives partial-failure reruns."""

from __future__ import annotations

import asyncio
import json
import logging

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pytest_mock import MockerFixture

from privacypark.core.exceptions import ExceptionGroup, UnknownParameterError
from privacypark.datatypes.domain import DomainConfig
from privacypark.datatypes.workflow import Dataset, GenerationModule, Generator, Modules, WorkflowConfig
from privacypark.generators.columns import restore_dtypes
from privacypark.generators.flow import GeneratorFlow, MissingDomainError, SingleRunGenerator, domain_summary_path
from privacypark.generators.preprocessing import domain_summary, inverse_transform_data
from privacypark.modules.generation import GenerationModule as GenerationModuleRunner
from privacypark.modules.generation.validation import SingleColumnDatasetError
from privacypark.ui.runtime import RuntimeMonitor
from privacypark.utils.resources import ResourcePool

from tests.generators.preprocessing.factories import encode, write_domain_summary


def _make_dataset(tmp_path: Path) -> tuple[Dataset, Path]:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for stem in ("alpha", "beta"):
        (data_dir / f"{stem}.csv").write_text("x,y\n1,2\n")
        (data_dir / f"{stem}.json").write_text('{"features": {"x": "continuous", "y": "continuous"}}')
    return Dataset(filename=str(data_dir / "*.csv"), domain=str(data_dir / "*.json")), data_dir


@pytest.mark.asyncio
async def test_create_samples_keys_domain_by_dataset_stem(tmp_path: Path) -> None:
    """Each domain symlink is named after its dataset and resolves to the matching domain file."""
    dataset, data_dir = _make_dataset(tmp_path)
    cfg = WorkflowConfig(
        dataset=dataset,
        modules=Modules(generation=GenerationModule(output_path=str(tmp_path / "out"), reps=1)),
    )
    module = GenerationModuleRunner(cfg, ui=None)

    await module.create_samples(repetition=0)

    rep = tmp_path / "out" / "rep=0"
    for stem in ("alpha", "beta"):
        assert (rep / f"{stem}.sample.csv").resolve() == (data_dir / f"{stem}.csv").resolve()
        assert (rep / f"{stem}.sample.csv.json").resolve() == (data_dir / f"{stem}.json").resolve()


@pytest.mark.asyncio
async def test_samples_save_full_domain(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "alpha.csv").write_text("x,size\n" + "".join(f"{i},{'sm'[i % 2]}\n" for i in range(10)))
    (data_dir / "alpha.json").write_text(
        '{"features": {"x": "continuous", "size": "ordinal"}, "features_categories": {"size": ["s", "m", "l"]}}'
    )
    cfg = WorkflowConfig(
        dataset=Dataset(filename=str(data_dir / "*.csv"), domain=str(data_dir / "*.json")),
        modules=Modules(generation=GenerationModule(output_path=str(tmp_path / "out"), reps=1, sample_count=3)),
    )

    await GenerationModuleRunner(cfg, ui=None).create_samples(repetition=0)

    summary = json.loads(domain_summary_path(tmp_path / "out", "alpha").read_text())
    assert summary == {
        "x": {"min": 0, "max": 9, "integer": True, "decimals": 0},
        "size": {"categories": ["s", "m", "l"]},
    }
    assert list(summary) == ["x", "size"]


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["privatepgm:mst", "builtin:resample"])
@pytest.mark.parametrize("sample_count", [None, 3])
async def test_csv_preserves_labels(
    tmp_path: Path, mocker: MockerFixture, model: str, sample_count: int | None
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "alpha.csv").write_text(
        "x,state,code\n1,01,1\n2,02,\n3,01,2\n4,03,3\n5,02,1\n6,None,1\n7,NaN,2\n8,N/A,3\n9,null,1\n10,n/a,2\n"
    )
    (data_dir / "alpha.json").write_text('{"features": {"x": "continuous", "state": "nominal", "code": "nominal"}}')
    out = tmp_path / "out"
    cfg = WorkflowConfig(
        dataset=Dataset(filename=str(data_dir / "*.csv"), domain=str(data_dir / "*.json")),
        modules=Modules(generation=GenerationModule(output_path=str(out), reps=1, sample_count=sample_count)),
    )
    await GenerationModuleRunner(cfg, ui=None).create_samples(repetition=0)
    runner = SingleRunGenerator(
        module_name="module.generation",
        sample_df_path=out / "rep=0" / "alpha.sample.csv",
        domain_path=out / "rep=0" / "alpha.sample.csv.json",
        summary_path=domain_summary_path(out, "alpha"),
        generator_config=Generator(model=model, name="identity"),
        rep=0,
        synth_count=None,
        output_path=out / "rep=0" / "model=identity",
        resource_pool=ResourcePool(num_gpus=0, num_cpus=1),
    )
    mocker.patch.object(runner, "run_generator_process", side_effect=lambda data, **_: data)

    await runner.run()

    summary = json.loads(runner.summary_path.read_text())
    labels = ["01", "02", "03", "None", "NaN", "N/A", "null", "n/a"]
    assert summary["state"] == {"categories": labels}
    assert summary["code"] == {"categories": ["1", "2", "3"]}
    sample = pd.read_csv(runner.sample_df_path, dtype=str, keep_default_na=False, na_values=[""])
    assert set(sample["state"]) <= set(labels)
    output = pd.read_csv(
        runner.output_path / "alpha.sample.synthetic.csv", dtype=str, keep_default_na=False, na_values=[""]
    )
    pd.testing.assert_frame_equal(output[["state", "code"]], sample[["state", "code"]])


@pytest.mark.asyncio
@pytest.mark.parametrize("sample_count", [None, 1])
async def test_repetitions_share_dataset_domains(
    tmp_path: Path, mocker: MockerFixture, sample_count: int | None
) -> None:
    dataset, data_dir = _make_dataset(tmp_path)
    (data_dir / "beta.csv").write_text("x,y\n3,4\n")
    output_dir = tmp_path / "out"
    cfg = WorkflowConfig(
        dataset=dataset,
        modules=Modules(generation=GenerationModule(output_path=str(output_dir), reps=2, sample_count=sample_count)),
        generators={name: Generator(model=f"builtin:{name}", name=name) for name in ("head", "resample")},
    )
    make_summary = mocker.patch("privacypark.modules.generation.domain_summary", wraps=domain_summary)

    await GenerationModuleRunner(cfg, ui=None).run()

    shared_paths = {output_dir / f"{stem}.domain.json" for stem in ("alpha", "beta")}
    assert set(output_dir.rglob("*.domain.json")) == shared_paths
    assert make_summary.call_count == 2
    original_contents = {path: path.read_bytes() for path in shared_paths}

    assert cfg.modules.generation is not None
    cfg.modules.generation.reps = 3
    await GenerationModuleRunner(cfg, ui=None).run()

    assert make_summary.call_count == 2
    assert {path: path.read_bytes() for path in shared_paths} == original_contents
    assert set(output_dir.rglob("*.domain.json")) == shared_paths
    assert not list(output_dir.rglob("*.domain.csv"))
    for rep in range(3):
        for stem in ("alpha", "beta"):
            source = pd.read_csv(data_dir / f"{stem}.csv")
            for generator in cfg.generators:
                result = pd.read_csv(output_dir / f"rep={rep}" / f"model={generator}" / f"{stem}.sample.synthetic.csv")
                pd.testing.assert_frame_equal(result, source)


@pytest.mark.asyncio
async def test_create_samples_is_idempotent_after_partial_failure(tmp_path: Path) -> None:
    """A rerun after a crash (checkpoint never written) recreates symlinks without FileExistsError."""
    dataset, _ = _make_dataset(tmp_path)
    cfg = WorkflowConfig(
        dataset=dataset,
        modules=Modules(generation=GenerationModule(output_path=str(tmp_path / "out"), reps=1)),
    )
    module = GenerationModuleRunner(cfg, ui=None)

    await module.create_samples(repetition=0)
    # Simulate a crash before the checkpoint was touched: symlinks exist, .chk does not.
    (tmp_path / "out" / "rep=0" / ".symlinks.chk").unlink()

    await module.create_samples(repetition=0)  # must not raise

    assert (tmp_path / "out" / "rep=0" / "alpha.sample.csv.json").is_symlink()


@pytest.mark.asyncio
async def test_single_column_dataset_is_rejected_before_any_work(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "alpha.csv").write_text("x\n1\n")
    (data_dir / "alpha.json").write_text("{}")
    out = tmp_path / "out"
    cfg = WorkflowConfig(
        dataset=Dataset(filename=str(data_dir / "*.csv"), domain=str(data_dir / "*.json")),
        modules=Modules(generation=GenerationModule(output_path=str(out), reps=1)),
    )

    with pytest.raises(SingleColumnDatasetError, match="needs at least two"):
        await GenerationModuleRunner(cfg, ui=None).run()

    assert not out.exists()


def test_dataset_domain_count_mismatch_is_rejected(tmp_path: Path) -> None:
    """Tests that unequal filename/domain counts are rejected when the config is built."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "alpha.csv").write_text("x\n1\n")
    (data_dir / "beta.csv").write_text("x\n1\n")
    (data_dir / "only.json").write_text("{}")

    with pytest.raises(ValueError, match=r"matched 2 file\(s\) but 'dataset\.domain' matched 1"):
        Dataset(filename=str(data_dir / "*.csv"), domain=str(data_dir / "only.json"))


def test_finding_samples_raises_when_one_has_no_domain(tmp_path: Path) -> None:
    """The flow derives the domain from each sample name and flags a missing one per-sample."""
    out = tmp_path / "out"
    (out / "rep=0").mkdir(parents=True)
    (out / "rep=0" / "orphan.sample.csv").write_text("x\n1\n")  # no orphan.sample.csv.json

    cfg = WorkflowConfig(
        modules=Modules(generation=GenerationModule(output_path=str(out), reps=1)),
        generators={"g": Generator(model="mod:Cls", name="g")},
    )
    flow = GeneratorFlow("module.generation", cfg, ui=None)

    with pytest.raises(MissingDomainError, match=r"orphan\.sample\.csv\.json"):
        flow._find_samples()


@pytest.mark.asyncio
async def test_run_starts_nothing_when_a_domain_is_missing(tmp_path: Path, mocker) -> None:
    out = tmp_path / "out"
    (out / "rep=0").mkdir(parents=True)
    (out / "rep=0" / "alpha.sample.csv").write_text("x\n1\n")
    (out / "rep=0" / "alpha.sample.csv.json").write_text("{}")
    (out / "rep=0" / "orphan.sample.csv").write_text("x\n1\n")  # sorts after alpha, has no domain

    cfg = WorkflowConfig(
        modules=Modules(generation=GenerationModule(output_path=str(out), reps=1)),
        generators={"g": Generator(model="builtin:head", name="g")},
    )
    flow = GeneratorFlow("module.generation", cfg, ui=None)
    run = mocker.patch.object(SingleRunGenerator, "run")

    with pytest.raises(MissingDomainError):
        await flow.run()

    run.assert_not_called()


@pytest.mark.asyncio
async def test_a_bad_fit_parameter_stops_the_run_before_anything_starts(tmp_path: Path, mocker) -> None:
    """Configuration errors must stop the whole workflow up front, not vanish mid-run."""
    out = tmp_path / "out"
    (out / "rep=0").mkdir(parents=True)
    (out / "rep=0" / "alpha.sample.csv").write_text("x\n1\n")
    (out / "rep=0" / "alpha.sample.csv.json").write_text("{}")
    cfg = WorkflowConfig(
        modules=Modules(generation=GenerationModule(output_path=str(out), reps=1)),
        generators={
            "typo": Generator(model="dpart:privbayes", fit_params={"nonsense": 1}, name="typo"),
            "ok": Generator(model="builtin:head", name="ok"),
        },
    )
    flow = GeneratorFlow("module.generation", cfg, ui=None)
    run = mocker.patch.object(SingleRunGenerator, "run")

    with pytest.raises(UnknownParameterError, match="nonsense"):
        await flow.run()

    run.assert_not_called()


@pytest.mark.asyncio
async def test_run_isolates_generator_failures(tmp_path: Path, caplog) -> None:
    """One generator failing must not cancel its siblings; run() logs each failure by name
    and raises them together."""
    out = tmp_path / "out"
    (out / "rep=0").mkdir(parents=True)
    (out / "rep=0" / "alpha.sample.csv").write_text("x\n1\n")
    (out / "rep=0" / "alpha.sample.csv.json").write_text("{}")
    cfg = WorkflowConfig(
        modules=Modules(generation=GenerationModule(output_path=str(out), reps=1)),
        generators={
            "boom": Generator(model="builtin:head", name="boom"),
            "ok": Generator(model="builtin:head", name="ok"),
        },
    )
    flow = GeneratorFlow("module.generation", cfg, ui=None)

    completed = []

    async def fake_run_each(generator_name: str, tasks: list) -> None:
        for task in tasks:
            task.cancel()
        if generator_name == "boom":
            raise RuntimeError("boom failed")
        await asyncio.sleep(0.01)  # still in flight when boom fails
        completed.append(generator_name)

    flow.run_each = fake_run_each

    with caplog.at_level(logging.ERROR), pytest.raises(ExceptionGroup) as excinfo:
        await flow.run()

    assert completed == ["ok"]  # 'ok' ran to completion despite 'boom' failing
    assert len(excinfo.value.exceptions) == 1
    assert "Generator 'boom' failed: boom failed" in caplog.text


async def test_flow_connects_monitor_to_resources_and_worker_lifecycle(tmp_path: Path, mocker) -> None:
    rep_folder = tmp_path / "rep=0"
    rep_folder.mkdir()
    (rep_folder / "alpha.sample.csv").write_text("x\n1\n2\n")
    (rep_folder / "alpha.sample.csv.json").write_text("{}")
    cfg = WorkflowConfig(modules=Modules(generation=GenerationModule(output_path=str(tmp_path), reps=1)))
    cfg.settings.num_cpus = 1
    cfg.settings.num_gpus = 0
    monitor = RuntimeMonitor()
    flow = GeneratorFlow("module.generation", cfg, SimpleNamespace(monitor=monitor))
    (runner,) = flow._build_runners(Generator(model="builtin:head", name="head"), flow._find_samples(), tmp_path)
    snapshots = []
    mark_ready = monitor.mark_resources_ready
    mark_started = monitor.mark_process_started

    def on_ready(**kwargs):
        mark_ready(**kwargs)
        snapshots.append(monitor.snapshot())

    def on_started(**kwargs):
        mark_started(**kwargs)
        snapshots.append(monitor.snapshot())

    mocker.patch.object(monitor, "mark_resources_ready", side_effect=on_ready)
    mocker.patch.object(monitor, "mark_process_started", side_effect=on_started)
    await runner.run_generator_process(pd.DataFrame({"x": [1, 2]}))

    ready, started = snapshots
    assert ready.processes[0].status == "launching"
    assert started.processes[0].status == "running"
    assert started.processes[0].process_id is not None
    assert ready.resources.assigned[0].run_id == runner.run_id
    assert started.resources.cpu_slots == (runner.run_id,)
    finished = monitor.snapshot()
    assert finished.processes[0].status == "succeeded"
    assert finished.succeeded_total == 1
    assert finished.resources.cpu_slots == (None,)
    assert not finished.resources.assigned


@pytest.mark.asyncio
async def test_resource_configuration_error_marks_queued_process_failed(tmp_path: Path, mocker) -> None:
    """A RuntimeError before launch must kick the process out of the queued state."""
    sample_path = tmp_path / "sample.csv"
    domain_path = tmp_path / "sample.csv.json"
    sample_path.write_text("x\n1\n")
    domain_path.write_text("{}")
    monitor = RuntimeMonitor()
    pool = ResourcePool(num_gpus=0, num_cpus=1)
    runner = SingleRunGenerator(
        module_name="module.generation",
        sample_df_path=sample_path,
        domain_path=domain_path,
        summary_path=tmp_path / "sample.domain.json",
        generator_config=Generator(model="rap:rap", name="rap"),
        rep=0,
        synth_count=1,
        output_path=tmp_path / "out",
        resource_pool=pool,
        monitor=monitor,
    )
    # Ask for more CPU slots than the pool owns, which the pool refuses before it starts anything
    runner.provider_config = replace(runner.provider_config, num_cpus=2)
    mocker.patch.object(pd.DataFrame, "to_parquet")

    with pytest.raises(RuntimeError, match="only 1 are available"):
        await runner.run_generator_process(pd.DataFrame({"x": [1]}))

    (record,) = monitor.snapshot().processes
    assert record.status == "failed"
    profile = json.loads(runner.profile_path.read_text())
    assert profile["status"] == "failed"
    assert profile["outcome"] == "error"
    assert record.finished_at is not None
    assert record.error is not None
    assert "only 1 are available" in record.error


def test_generator_flow_auto_detects_gpus_when_setting_is_omitted(tmp_path: Path, monkeypatch, mocker) -> None:
    """The default None setting preserves automatic device discovery, which asks the driver, not a framework."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    mocker.patch("privacypark.generators.flow.available_gpu_count", return_value=3)
    cfg = WorkflowConfig(
        modules=Modules(generation=GenerationModule(output_path=str(tmp_path / "out"))),
    )

    flow = GeneratorFlow("module.generation", cfg, ui=None)

    assert len(flow.resource_pool._gpus) == 3


@pytest.mark.asyncio
async def test_csv_restores_dtypes(tmp_path: Path, mocker) -> None:
    sample_path = tmp_path / "sample.csv"
    domain_path = tmp_path / "sample.csv.json"
    sample_path.write_text("count,score,active,label\n20,1.5,true,alpha\n35,2.5,false,beta\n")
    domain_path.write_text(
        '{"features":{"count":"continuous","score":"continuous","active":"nominal","label":"nominal"}}'
    )
    summary_path = write_domain_summary(sample_path, domain_path)
    runner = SingleRunGenerator(
        module_name="module.generation",
        sample_df_path=sample_path,
        domain_path=domain_path,
        summary_path=summary_path,
        generator_config=Generator(model="builtin:resample", name="resample"),
        rep=0,
        synth_count=1,
        output_path=tmp_path / "out",
        resource_pool=ResourcePool(num_gpus=0, num_cpus=1),
    )
    mocker.patch.object(runner, "generate_from_encoded_data", return_value=pd.DataFrame())
    mocker.patch(
        "privacypark.generators.flow.inverse_transform_data",
        return_value=pd.DataFrame(
            {
                "count": [35.000000000000004, 19.999999999999996],
                "score": [1.625, 2.25],
                "active": [False, True],
                "label": ["beta", "alpha"],
            }
        ),
    )

    await runner.run()

    output_path = runner.output_path / "sample.synthetic.csv"
    output = pd.read_csv(output_path)
    source = pd.read_csv(sample_path)
    pd.testing.assert_series_equal(output.dtypes, source.dtypes)
    pd.testing.assert_frame_equal(
        output,
        # Round score to one decimal place, matching the source data.
        pd.DataFrame({"count": [35, 20], "score": [1.6, 2.2], "active": [False, True], "label": ["beta", "alpha"]}),
    )
    assert [line.split(",")[0] for line in output_path.read_text().splitlines()[1:]] == ["35", "20"]


@pytest.mark.asyncio
async def test_zero_synth_count_writes_empty_csv_without_generation(tmp_path: Path, mocker) -> None:
    sample_path = tmp_path / "sample.csv"
    domain_path = tmp_path / "sample.csv.json"
    sample_path.write_text("count,score,active,label\n20,1.5,true,alpha\n35,2.5,false,beta\n")
    domain_path.write_text(
        '{"features":{"count":"continuous","score":"continuous","active":"nominal","label":"nominal"}}'
    )
    summary_path = write_domain_summary(sample_path, domain_path)
    runner = SingleRunGenerator(
        module_name="module.generation",
        sample_df_path=sample_path,
        domain_path=domain_path,
        summary_path=summary_path,
        generator_config=Generator(model="builtin:resample", name="resample"),
        rep=0,
        synth_count=0,
        output_path=tmp_path / "out",
        resource_pool=ResourcePool(num_gpus=0, num_cpus=1),
    )
    generate = mocker.patch.object(runner, "generate_from_encoded_data")

    await runner.run()

    generate.assert_not_called()
    output = pd.read_csv(runner.output_path / "sample.synthetic.csv")
    assert output.columns.tolist() == ["count", "score", "active", "label"]
    assert len(output) == 0


def test_restore_dtypes_skips_invalid_column(caplog) -> None:
    data = pd.DataFrame({"count": [1e30], "score": [2]})
    dtypes = pd.Series({"count": np.dtype("int64"), "score": np.dtype("float64")})

    with caplog.at_level(logging.WARNING):
        result, failed_columns = restore_dtypes(data, dtypes)

    assert result["count"].dtype == np.dtype("float64")
    assert result["score"].dtype == np.dtype("float64")
    assert failed_columns == ["count"]
    assert "Could not convert column count to int64; keeping its current type." in caplog.text


def test_restore_nullable_integers() -> None:
    data = pd.DataFrame({"count": [1.2, np.nan]})

    result, failed_columns = restore_dtypes(data, pd.Series({"count": np.dtype("int64")}))

    assert failed_columns == []
    assert result["count"].dtype == "Int64"
    assert result["count"].tolist() == [1, pd.NA]


def test_minmax_decoding_restores_dtypes() -> None:
    source = pd.DataFrame(
        {
            "count": pd.Series([1, 2, 3], dtype="int64"),
            "active": pd.Series([True, False, True], dtype="bool"),
            "score": pd.Series([0.5, 1.5, 2.5], dtype="float64"),
            "label": pd.Series(["a", "b", "a"], dtype="category"),
        }
    )
    domain = DomainConfig.from_json_string(
        '{"features":{"count":"continuous","active":"continuous","score":"continuous","label":"nominal"}}'
    )

    encoded, preprocessor = encode(source, domain, "OrdinalEncoder", "minmax")
    # Boolean values must be rounded before casting, so 0.3 becomes False.
    encoded["minmax__active"] = [0.3, 0.7, 0.9]

    result, failed_columns = restore_dtypes(inverse_transform_data(encoded, preprocessor), source.dtypes)

    assert failed_columns == []
    pd.testing.assert_series_equal(result.dtypes, source.dtypes)
    assert result["active"].tolist() == [False, True, True]
