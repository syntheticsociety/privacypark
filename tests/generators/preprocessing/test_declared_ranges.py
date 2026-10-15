"""Configured population bounds and bin edges of continuous columns."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from privacypark.datatypes import DomainConfig
from privacypark.generators.preprocessing import (
    domain_summary,
    get_bounds_from_preprocessor,
    get_domain_from_preprocessor,
    inverse_transform_data,
    population_types,
    transform_data,
)


if TYPE_CHECKING:
    from sklearn.compose import ColumnTransformer


def _domain(**declared: Any) -> DomainConfig:
    return DomainConfig.from_dict({"features": {"x": "continuous", "label": "nominal"}, **declared})


def _encode(df: pd.DataFrame, domain: DomainConfig, continuous_encoder: str) -> tuple[pd.DataFrame, ColumnTransformer]:
    return transform_data(df, domain, "OrdinalEncoder", continuous_encoder, 7, summary=domain_summary(df, domain))


DATA = pd.DataFrame({"x": [10.0, 20.0, 50.0], "label": ["a", "b", "a"]})


def test_bounds_override_data_range() -> None:
    summary = domain_summary(DATA, _domain(features_bounds={"x": [0, 200]}))

    assert (summary["x"]["min"], summary["x"]["max"]) == (0, 200)


def test_edges_define_bounds() -> None:
    summary = domain_summary(DATA, _domain(features_bin_edges={"x": [5, 30, 60]}))

    assert (summary["x"]["min"], summary["x"]["max"]) == (5, 60)


def test_minmax_uses_bounds() -> None:
    encoded, processor = _encode(DATA, _domain(features_bounds={"x": [0, 200]}), "minmax")

    assert encoded["minmax__x"].tolist() == [0.05, 0.1, 0.25]
    assert inverse_transform_data(encoded.assign(minmax__x=[0.0, 0.5, 1.0]), processor)["x"].tolist() == [0, 100, 200]


@pytest.mark.parametrize(
    ("values", "declared", "bins", "edges"),
    [
        ([10, 20, 50], {"features_bin_edges": {"x": [0, 15, 40, 100]}}, 32, [0, 15, 40, 100]),
        (list(range(10)), {}, 10, np.arange(-0.5, 10)),
        (list(range(10)), {}, 32, np.arange(-0.5, 10)),
        (list(range(-5, 5)), {}, 3, [-5.5, -2.5, 0.5, 4.5]),
        ([1, 9], {"features_bounds": {"x": [0.2, 9.8]}}, 32, np.arange(0.5, 10)),
        ([1, 1], {"features_bounds": {"x": [0.2, 1.8]}}, 32, [0.5, 1.5]),
        ([0.0, 0.5, 1.0], {}, 2, [0, 0.5, 1]),
        *[
            (edges, {"features_bin_edges": {"x": edges}}, 32, edges)
            for edges in ([2**52, 2**52 + 4], [-(2**52) - 4, -(2**52)])
        ],
    ],
)
def test_kbin_uses_edges(values, declared, bins, edges) -> None:
    data = pd.DataFrame({"x": values, "label": "a"})
    domain = _domain(preprocessing={"continuous_binning": bins}, **declared)
    encoded, processor = _encode(data, domain, "kbin")
    transformer = processor.named_transformers_["kbin"]
    np.testing.assert_array_equal(transformer.bin_edges_[0], edges)
    count = len(edges) - 1
    assert get_domain_from_preprocessor(processor)["kbin__x"] == count
    assert get_bounds_from_preprocessor(encoded, processor)["kbin__x"] == {"categories": list(range(count))}

    repeated = pd.concat([encoded] * 100, ignore_index=True)
    decoded = inverse_transform_data(repeated, processor)
    pd.testing.assert_frame_equal(processor.transform(decoded), repeated)
    if not domain.features_bin_edges and domain_summary(data, domain)["x"]["integer"]:
        rounded, _ = population_types(decoded, data.dtypes, domain_summary(data, domain))
        pd.testing.assert_frame_equal(processor.transform(rounded), repeated)
        assert rounded["x"].between(*domain.declared_bounds().get("x", (min(values), max(values)))).all()
        if np.all(np.diff(edges) == 1):
            np.testing.assert_array_equal(rounded["x"], np.tile(values, 100))


def test_single_bin_preserves_variation() -> None:
    encoded, processor = _encode(DATA, _domain(features_bin_edges={"x": [0, 100]}), "kbin")

    decoded = inverse_transform_data(pd.concat([encoded] * 100, ignore_index=True), processor)

    assert encoded["kbin__x"].tolist() == [0, 0, 0]
    assert decoded["x"].nunique() > 3
    assert decoded["x"].between(0, 100).all()


@pytest.mark.parametrize("continuous_encoder", ["minmax", "kbin", "passthrough"])
def test_reject_out_of_bounds_values(continuous_encoder: str) -> None:
    domain = _domain(features_bounds={"x": [0, 30]})

    with pytest.raises(ValueError, match=r"'x' has values outside its configured range \[0, 30\]: \[50.0\]"):
        _encode(DATA, domain, continuous_encoder)


@pytest.mark.parametrize(
    ("declared", "message"),
    [
        ({"features_bounds": {"y": [0, 1]}}, "features_bounds contains column names not listed in 'features'"),
        ({"features_bounds": {"label": [0, 1]}}, "features_bounds only supports continuous columns"),
        ({"features_bin_edges": {"label": [0, 1]}}, "features_bin_edges only supports continuous columns"),
        ({"features_bounds": {"x": [5, 5]}}, "must be \\[min, max\\], with min < max"),
        ({"features_bounds": {"x": [0, 1, 2]}}, "must be \\[min, max\\]"),
        ({"features_bin_edges": {"x": [0, 2, 1]}}, "at least two numbers in strictly increasing order"),
        ({"features_bin_edges": {"x": [0]}}, "at least two numbers in strictly increasing order"),
        ({"features_bounds": {"x": [-1e308, 1e308]}}, "difference between the bounds.*is too large to represent"),
        (
            {"features_bin_edges": {"x": [-1e308, 0, 1e308]}},
            "difference between the first and last bin edges.*is too large",
        ),
        ({"features_bounds": {"x": [0, np.inf]}}, "no NaN or infinite values"),
        ({"features_bin_edges": {"x": [0, np.nan, 1]}}, "no NaN or infinite values"),
        (
            {"features_bounds": {"x": [0, 100]}, "features_bin_edges": {"x": [0, 50]}},
            "must match its bounds",
        ),
    ],
)
def test_reject_invalid_ranges(declared: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _domain(**declared)


def test_null_ranges() -> None:
    domain = _domain(features_bounds=None, features_bin_edges=None)

    assert domain.declared_bounds() == {}


@pytest.mark.asyncio
async def test_sampling_rejects_out_of_bounds_data(tmp_path: Path) -> None:
    from privacypark.datatypes.workflow import Dataset, GenerationModule, Modules, WorkflowConfig
    from privacypark.modules.generation import GenerationModule as GenerationModuleRunner

    (tmp_path / "alpha.csv").write_text("x,label\n10,a\n20,b\n50,a\n")
    (tmp_path / "alpha.json").write_text(
        '{"features": {"x": "continuous", "label": "nominal"}, "features_bounds": {"x": [0, 30]}}'
    )
    cfg = WorkflowConfig(
        dataset=Dataset(filename=str(tmp_path / "alpha.csv"), domain=str(tmp_path / "alpha.json")),
        modules=Modules(generation=GenerationModule(output_path=str(tmp_path / "out"), sample_count=1)),
    )

    with pytest.raises(ValueError, match="outside its configured range"):
        await GenerationModuleRunner(cfg, ui=None).create_samples(repetition=0)


def test_log_bins_preserve_median() -> None:
    values = np.random.default_rng(0).lognormal(0, 1.5, 5000)
    upper = float(np.ceil(values.max()))
    edges = [0.0, *np.geomspace(0.01, upper, 32)[1:].tolist()]
    data = pd.DataFrame({"x": values, "label": "a"})

    def decoded_median(**declared: Any) -> float:
        encoded, processor = _encode(data, _domain(**declared), "kbin")
        return inverse_transform_data(encoded, processor)["x"].median()

    assert decoded_median(features_bounds={"x": [0, upper]}) > 2 * np.median(values)
    assert abs(decoded_median(features_bin_edges={"x": edges}) - np.median(values)) < 0.1
