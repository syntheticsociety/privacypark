"""Early reject of data samples that generator would likely fail on."""

import asyncio
import json
import logging

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from privacypark.datatypes import DomainConfig
from privacypark.datatypes.workflow import Dataset, GenerationModule, Generator, Modules, WorkflowConfig
from privacypark.modules.generation import GenerationModule as GenerationModuleRunner
from privacypark.modules.generation.validation import (
    DuplicateColumnError,
    InvalidSampleError,
    SingleColumnDatasetError,
    check_columns,
    read_header,
    validate_sample,
    warn_high_cardinality,
    warn_missing_values,
)


SOURCE = Path("/data/alpha.csv")


def domain(**features: str) -> DomainConfig:
    return DomainConfig.from_dict({"features": features})


def test_a_single_column_is_reported_before_anything_else() -> None:
    data = pd.DataFrame({"only": [np.nan, np.nan]})

    with pytest.raises(SingleColumnDatasetError, match="needs at least two"):
        validate_sample(data, SOURCE, domain(only="continuous"))


def test_a_draw_with_no_rows_is_rejected() -> None:
    data = pd.DataFrame({"a": [1.0], "b": [2.0]}).iloc[:0]

    with pytest.raises(InvalidSampleError, match="has no rows"):
        validate_sample(data, SOURCE, domain(a="continuous", b="continuous"))


def test_a_column_that_is_empty_in_this_draw_is_rejected() -> None:
    data = pd.DataFrame({"a": [1.0, 2.0], "b": [np.nan, np.nan]})

    with pytest.raises(InvalidSampleError, match=r"\['b'\] that are missing everywhere"):
        validate_sample(data, SOURCE, domain(a="continuous", b="continuous"))


def test_sample_allows_empty_columns() -> None:
    data = pd.DataFrame({"a": [1.0, 2.0], "b": [np.nan, np.nan]})

    validate_sample(data, SOURCE, domain(a="continuous", b="continuous"), allow_empty_columns=True)


def test_an_empty_column_of_any_declared_type_is_rejected() -> None:
    data = pd.DataFrame({"a": [1.0, 2.0], "label": [None, None]})

    with pytest.raises(InvalidSampleError, match=r"\['label'\]"):
        validate_sample(data, SOURCE, domain(a="continuous", label="nominal"))


def test_non_numeric_continuous_values_name_their_column_and_values() -> None:
    data = pd.DataFrame({"cont": [1.0, 2.0, 3.0], "amount": ["1.5", "twelve", "3"]})

    with pytest.raises(InvalidSampleError, match=r"'amount' has 1 \('twelve'\)"):
        validate_sample(data, SOURCE, domain(cont="continuous", amount="continuous"))


def test_numeric_text_in_a_continuous_column_stays_legal() -> None:
    data = pd.DataFrame({"amount": ["1.5", "2", "3"], "other": [1.0, 2.0, 3.0]})

    validate_sample(data, SOURCE, domain(amount="continuous", other="continuous"))


def test_numeric_text_that_overflows_once_converted_is_caught() -> None:
    data = pd.DataFrame({"amount": ["1e308", "-1e308", "0"], "other": [1.0, 2.0, 3.0]})

    with pytest.raises(InvalidSampleError, match=r"\['amount'\].*too far apart"):
        validate_sample(data, SOURCE, domain(amount="continuous", other="continuous"))


def test_an_infinity_in_a_continuous_column_is_rejected() -> None:
    data = pd.DataFrame({"a": [1.0, np.inf], "b": [1.0, 2.0]})

    with pytest.raises(InvalidSampleError, match=r"\['a'\].*infinities"):
        validate_sample(data, SOURCE, domain(a="continuous", b="continuous"))


def test_missing_values_are_not_mistaken_for_non_numeric_ones() -> None:
    data = pd.DataFrame({"amount": [1.5, np.nan, 3.0], "other": [1.0, 2.0, 3.0]})

    validate_sample(data, SOURCE, domain(amount="continuous", other="continuous"))


def test_a_nominal_column_of_text_is_left_alone() -> None:
    data = pd.DataFrame({"label": ["a", "b"], "amount": [1.0, 2.0]})

    validate_sample(data, SOURCE, domain(label="nominal", amount="continuous"))


def test_the_checks_needing_a_domain_are_skipped_without_one() -> None:
    data = pd.DataFrame({"amount": ["twelve", "x"], "other": [1.0, 2.0]})

    validate_sample(data, SOURCE, domain=None)


def header_of(tmp_path: Path, text: str) -> list[str]:
    path = tmp_path / "alpha.csv"
    path.write_text(text)
    return read_header(path)


def test_the_header_is_read_as_the_file_spells_it(tmp_path: Path) -> None:
    assert header_of(tmp_path, "a,b\n1,2\n") == ["a", "b"]


def test_surrounding_whitespace_and_a_byte_order_mark_are_stripped(tmp_path: Path) -> None:
    assert header_of(tmp_path, "﻿ a , b \n1,2\n") == ["a", "b"]


def test_quoted_names_holding_a_comma_stay_one_column(tmp_path: Path) -> None:
    assert header_of(tmp_path, '"a,b",c\n1,2\n') == ["a,b", "c"]


def test_leading_blank_lines_are_skipped_like_read_csv_skips_them(tmp_path: Path) -> None:
    assert header_of(tmp_path, "\n\na,b\n1,2\n") == ["a", "b"]


def test_an_empty_name_is_numbered_the_way_pandas_numbers_it(tmp_path: Path) -> None:
    """Test edge case with a trailing comma (real column for pandas)."""
    path = tmp_path / "alpha.csv"
    path.write_text("a,,\n1,2,3\n")

    assert read_header(path) == ["a", "Unnamed: 1", "Unnamed: 2"]
    assert list(pd.read_csv(path).columns) == ["a", "Unnamed: 1", "Unnamed: 2"]
    check_columns(read_header(path), path)  # must not read the two empties as a repeat


def test_a_repeated_column_name_is_rejected_and_named(tmp_path: Path) -> None:
    path = tmp_path / "alpha.csv"
    path.write_text("a,b,a\n1,2,3\n")
    assert list(pd.read_csv(path).columns) == ["a", "b", "a.1"]

    with pytest.raises(DuplicateColumnError, match=r"duplicate column\(s\) \['a'\]"):
        check_columns(read_header(path), path)


def test_a_file_of_one_column_repeated_is_still_a_one_column_file(tmp_path: Path) -> None:
    path = tmp_path / "alpha.csv"
    path.write_text("a,a\n1,2\n")

    with pytest.raises(DuplicateColumnError):
        check_columns(read_header(path), path)


@pytest.mark.asyncio
async def test_a_repeated_column_stops_the_run_before_any_output_exists(tmp_path: Path) -> None:
    cfg = _workflow(tmp_path, "x,y,x\n1,2,3\n", sample_count=None)

    with pytest.raises(DuplicateColumnError, match=r"\['x'\]"):
        await GenerationModuleRunner(cfg, ui=None).run()

    assert not (tmp_path / "out").exists()


def warnings_for(caplog, data: pd.DataFrame, models: list[str]) -> str:
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        warn_missing_values(data, SOURCE, models)
    return caplog.text


def test_a_sample_with_no_missing_values_warns_about_nothing(caplog) -> None:
    data = pd.DataFrame({"a": [1, 2], "b": [3, 4]})

    assert warnings_for(caplog, data, ["dpart:privbayes"]) == ""


def test_missing_values_are_counted_per_column_and_the_file_named(caplog) -> None:
    data = pd.DataFrame({"a": [1.0, np.nan], "b": [3, 4]})

    assert "alpha.csv: missing values in 1 of 2 column(s): a (1)" in warnings_for(caplog, data, [])


def test_the_generators_that_reject_missing_values_are_named(caplog) -> None:
    data = pd.DataFrame({"a": [1.0, np.nan], "b": [3, 4]})

    lines = warnings_for(caplog, data, ["dpart:privbayes", "builtin:head"])

    assert "dpart:privbayes will reject them" in lines
    assert "builtin:head" not in lines


def test_the_generators_that_only_struggle_are_separated_from_the_ones_that_refuse(caplog) -> None:
    data = pd.DataFrame({"a": [1.0, np.nan], "b": [3, 4]})

    lines = warnings_for(caplog, data, ["sdv:CTGANSynthesizer", "rap:rap"])

    assert "rap:rap will reject them" in lines
    assert "sdv:CTGANSynthesizer cannot model them" in lines
    assert "sdv:CTGANSynthesizer will reject them" not in lines


def test_a_synthcity_plugin_is_judged_on_its_own_name(caplog) -> None:
    data = pd.DataFrame({"a": [1.0, np.nan], "b": [3, 4]})

    assert "synthcity:ctgan will reject them" in warnings_for(caplog, data, ["synthcity:ctgan"])
    assert "synthcity:privbayes will reject them" not in warnings_for(caplog, data, ["synthcity:privbayes"])
    # A model that refuses missing values is not also reported as merely struggling with them.
    assert "synthcity:ctgan cannot model them" not in warnings_for(caplog, data, ["synthcity:ctgan"])


def _workflow(tmp_path: Path, rows: str, *, sample_count: int | None, reps: int = 1) -> WorkflowConfig:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "alpha.csv").write_text(rows)
    (data_dir / "alpha.json").write_text('{"features": {"x": "continuous", "y": "continuous"}}')
    return WorkflowConfig(
        dataset=Dataset(filename=str(data_dir / "*.csv"), domain=str(data_dir / "*.json")),
        modules=Modules(
            generation=GenerationModule(output_path=str(tmp_path / "out"), reps=reps, sample_count=sample_count)
        ),
        generators={"g": Generator(model="dpart:privbayes", name="g")},
    )


@pytest.mark.asyncio
async def test_a_symlinked_source_is_validated_even_though_it_is_never_drawn(tmp_path: Path) -> None:
    cfg = _workflow(tmp_path, "x,y\n1,\n2,\n", sample_count=None)

    with pytest.raises(InvalidSampleError, match=r"\['y'\]"):
        await GenerationModuleRunner(cfg, ui=None).create_samples(repetition=0)


@pytest.mark.asyncio
async def test_full_dataset_validation_with_sampling(tmp_path: Path) -> None:
    cfg = _workflow(tmp_path, "x,y\n1,2\n3,inf\n", sample_count=1)

    with pytest.raises(InvalidSampleError, match="infinities"):
        await GenerationModuleRunner(cfg, ui=None).create_samples(repetition=0)


@pytest.mark.asyncio
async def test_a_drawn_sample_is_validated_and_not_written(tmp_path: Path) -> None:
    cfg = _workflow(tmp_path, "x,y\n1,2\n3,4\n", sample_count=0)

    with pytest.raises(InvalidSampleError, match="has no rows"):
        await GenerationModuleRunner(cfg, ui=None).create_samples(repetition=0)

    assert not (tmp_path / "out" / "rep=0" / "alpha.sample.csv").exists()


@pytest.mark.asyncio
async def test_missing_values_are_warned_about_once_per_run_not_once_per_repetition(tmp_path: Path, caplog) -> None:
    cfg = _workflow(tmp_path, "x,y\n1,2\n3,\n", sample_count=None, reps=3)
    module = GenerationModuleRunner(cfg, ui=None)

    with caplog.at_level(logging.DEBUG):
        for repetition in range(3):
            await module.create_samples(repetition=repetition)

    warned = [record for record in caplog.records if "missing values" in record.message]
    assert len(warned) == 1
    # Not at the level the progress messages use: this run is heading for a refusal in a worker.
    assert warned[0].levelno == logging.WARNING
    assert "dpart:privbayes will reject them" in caplog.text


class TestHighCardinalityWarning:
    """Test what happens when privacypark is given datasets with identifier-like columns"""

    @staticmethod
    def _domain(feature: str = "nominal") -> DomainConfig:
        return DomainConfig.from_dict({"features": {"code": feature, "age": "continuous"}})

    @staticmethod
    def _frame(distinct: int, rows: int) -> pd.DataFrame:
        codes = [f"C{index % distinct}" for index in range(rows)]
        return pd.DataFrame({"code": codes, "age": [float(index) for index in range(rows)]})

    @pytest.mark.parametrize("feature", ["nominal", "ordinal"])
    def test_one_value_per_row_is_reported(self, feature: str, caplog) -> None:
        with caplog.at_level(logging.WARNING):
            warn_high_cardinality(self._frame(500, 500), Path("acs.csv"), self._domain(feature))

        assert any("almost one value per row" in record.message for record in caplog.records)
        assert any("code" in record.getMessage() for record in caplog.records)

    @pytest.mark.parametrize(("distinct", "rows"), [(51, 5000), (3, 500), (10, 100)])
    def test_an_ordinary_category_column_is_not_reported(self, distinct: int, rows: int, caplog) -> None:
        with caplog.at_level(logging.WARNING):
            warn_high_cardinality(self._frame(distinct, rows), Path("acs.csv"), self._domain())

        assert not caplog.records

    def test_a_small_sample_is_not_reported(self, caplog) -> None:
        with caplog.at_level(logging.WARNING):
            warn_high_cardinality(self._frame(20, 20), Path("acs.csv"), self._domain())

        assert not caplog.records

    def test_a_continuous_column_is_not_reported(self, caplog) -> None:
        domain = DomainConfig.from_dict({"features": {"code": "continuous", "age": "continuous"}})
        frame = pd.DataFrame({"code": [float(index) for index in range(500)], "age": [1.0] * 500})

        with caplog.at_level(logging.WARNING):
            warn_high_cardinality(frame, Path("acs.csv"), domain)

        assert not caplog.records

    def test_no_domain_means_nothing_to_check(self, caplog) -> None:
        with caplog.at_level(logging.WARNING):
            warn_high_cardinality(self._frame(500, 500), Path("acs.csv"), None)

        assert not caplog.records


def test_ctabgan_and_tablediffusion_reject_missing_values_up_front(caplog) -> None:
    data = pd.DataFrame({"a": [1.0, np.nan], "b": [3, 4]})

    lines = warnings_for(caplog, data, ["ctabgan:ctabganplus", "tablediffusion:tablediffusion"])

    assert "ctabgan:ctabganplus will reject them" in lines
    assert "tablediffusion:tablediffusion will reject them" in lines


def test_a_run_without_generators_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    from privacypark.core.exceptions import PrivacyParkError
    from privacypark.datatypes.workflow import structure_workflow_config
    from privacypark.modules.generation import GenerationModule

    (tmp_path / "acs.csv").write_text("a,b\n1,x\n2,y\n", encoding="utf-8")
    (tmp_path / "acs.json").write_text(json.dumps({"features": {"a": "continuous", "b": "nominal"}}), encoding="utf-8")
    config = structure_workflow_config(
        {
            "settings": {"seed": 1, "num_gpus": 0, "modules": ["modules.generation"]},
            "dataset": {"filename": str(tmp_path / "acs.csv"), "domain": str(tmp_path / "acs.json")},
            "generators": {},
            "modules": {"generation": {"output_path": str(tmp_path / "evaluation")}},
        }
    )

    with pytest.raises(PrivacyParkError, match="produce no synthetic data"):
        asyncio.run(GenerationModule(config, None).run())
    assert not (tmp_path / "evaluation").exists()
