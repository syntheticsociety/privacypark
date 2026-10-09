import logging
import sys

from contextlib import nullcontext
from typing import Any
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from privacypark.core.exceptions import PrivacyParkError, UnknownParameterError
from privacypark.generators.actors.base import AbstractActor
from privacypark.generators.registry import GeneratorRegistry
from privacypark.utils import random as pp_random

from .helpers import MockModel
from tests.generators.actor.helpers import model_instance


# TODO: we do not yet include TabPFN as its model weights to be downloaded first from HuggingFace.abs
# Consider adding them to the CI cache, with a relaxed local test on mock weights.
PROVIDERS = [
    "builtin",
    "sdv",
    "synthcity",
    "dpart",
    "dpmm",
    "rap",
    "rappp",
    "ctabgan",
    "privatepgm",
    "tablediffusion",
    "mostlyai",
    "begreat",
    "realtabformer",
    "synthyverse",
]


def actor_class(provider: str) -> type:
    return GeneratorRegistry.provider_config(provider).actor


@pytest.mark.parametrize(
    "actor_config",
    [
        ("synthcity", "dpgan", {"epsilon": 2.0, "delta": 3e-6}, {}),
        ("synthcity", "pategan", {"epsilon": 2.0, "delta": 3e-6}, {}),
        ("synthcity", "privbayes", {"epsilon": 2.0}, {}),
        ("dpart", "privbayes", {"epsilon": 2.0}, {}),
        ("privatepgm", "aim", {"epsilon": 2.0, "delta": 3e-6}, {}),
        ("privatepgm", "mst", {"epsilon": 2.0, "delta": 3e-6}, {}),
        ("rap", "rapsoftmax", {}, {"epsilon": 2.0, "delta": 3e-6}),
    ],
)
def test_dp_parameters_are_forwarded(
    actor_config: tuple[str, str, dict, dict],
    sample_dataframe: pd.DataFrame,
    mocker: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Unseeded on purpose, so no actor injects seeding kwargs (covered in test_seeding.py)
    monkeypatch.setattr(pp_random, "RANDOM_SEED", None)
    provider, model_name, model_params, fit_params = actor_config
    actor = actor_class(provider)(model_name, model_params=model_params, fit_params=fit_params)
    mocker.patch.object(actor, "_get_model_cls", return_value=MockModel)

    model = actor.fit_model(sample_dataframe)

    assert model.init_kwargs == model_params
    assert {key: model.fit_kwargs[key] for key in fit_params} == fit_params


def test_ctabgan_passes_inferred_column_types(sample_dataframe: pd.DataFrame, mocker: Mock) -> None:
    actor = actor_class("ctabgan")("ctabganplus")
    mocker.patch.object(actor, "_get_model_cls", return_value=MockModel)

    model = actor.fit_model(sample_dataframe)

    assert model.init_kwargs == {}
    assert set(model.fit_kwargs) == {"categorical", "mixed", "non_categorical"}


def test_dpart_rejects_fit_params() -> None:
    """DPart's engines take their options in the constructor, so they belong in model_params."""
    with pytest.raises(UnknownParameterError, match=r"Unknown fit_params 'epsilon'.*must be keyword-only"):
        actor_class("dpart")("privbayes", fit_params={"epsilon": 2.0})


@pytest.mark.parametrize("model_name", ["aim", "mst"])
def test_privatepgm_models_store_privacy_parameters(model_name: str) -> None:
    actor = actor_class("privatepgm")(model_name, model_params={"epsilon": 2.0, "delta": 3e-6})
    model = model_instance(actor)

    assert (model.epsilon, model.delta) == (2.0, 3e-6)


BAD_BUDGETS = [
    ({"epsilon": 0.0, "delta": 1e-6}, "epsilon"),
    ({"epsilon": -1.0, "delta": 1e-6}, "epsilon"),
    ({"epsilon": 1.0, "delta": 1.0}, "delta"),
    ({"epsilon": 1.0, "delta": 0.0}, "delta"),
]


@pytest.mark.parametrize(("budget", "offender"), BAD_BUDGETS)
def test_privatepgm_rejects_impossible_privacy_budgets(budget: dict, offender: str) -> None:
    actor = actor_class("privatepgm")("aim", model_params=budget)

    with pytest.raises(ValueError, match=offender):
        model_instance(actor)


@pytest.mark.parametrize(("budget", "offender"), BAD_BUDGETS)
def test_rap_rejects_impossible_privacy_budgets(
    budget: dict, offender: str, sample_dataframe: pd.DataFrame, mocker: Mock
) -> None:
    actor = actor_class("rap")("rapsoftmax", fit_params=budget)
    mocker.patch.object(actor, "_get_model_cls", return_value=MockModel)

    with pytest.raises(ValueError, match=offender):
        actor.fit_model(sample_dataframe)


def test_rap_records_its_settings_in_the_profile(sample_dataframe: pd.DataFrame) -> None:
    actor = actor_class("rap")("rapsoftmax")
    model = Mock(run_info={"rounds": 25, "max_queries_per_step": 10000})

    actor.fit(model, sample_dataframe, epsilon=1.0, delta=1e-6, domain={"a": 2})

    assert actor.run_metadata == {"rounds": 25, "max_queries_per_step": 10000}


@pytest.mark.parametrize(
    ("values", "reported"),
    [
        ([0, -1, 1], r"\[-1\.0\]"),
        ([0.0, float("nan")], r"\[nan\]"),
        ([-5.0, float("nan")], r"\[-5\.0, nan\]"),
        (pd.array([0, None, -5], dtype="Int64"), r"\[-5\.0, nan\]"),
    ],
)
def test_rap_rejects_values_it_cannot_encode(values, reported: str, mocker: Mock) -> None:
    actor = actor_class("rap")("rapsoftmax")
    mocker.patch.object(actor, "_get_model_cls", return_value=MockModel)

    with pytest.raises(ValueError, match=f"RAP cannot encode.*'age' contains {reported}"):
        actor.fit_model(pd.DataFrame({"age": values}))


def test_rap_rejects_the_unknown_code_the_encoder_writes(mocker: Mock) -> None:
    actor = actor_class("rap")("rapsoftmax")
    mocker.patch.object(actor, "_get_model_cls", return_value=MockModel)

    with pytest.raises(ValueError, match=r"RAP cannot encode.*'age' contains \[-1\.0\]"):
        actor.fit_model(pd.DataFrame({"age": [-1, 0, 1]}))


@pytest.mark.parametrize("epsilon", [None, 1.0])
def test_rappp_rejects_a_delta_below_its_fixed_value(epsilon: float | None) -> None:
    actor = actor_class("rappp")("rappp")

    with pytest.raises(ValueError, match="fixes delta"):
        actor.fit(Mock(), pd.DataFrame({"x": range(100)}), epsilon=epsilon, delta=1e-9)


def tabpfn_actor(mocker: Mock, *, max_rows: int, max_features: int):
    actor = actor_class("tabpfn")("tabpfn_unsupervised")
    mocker.patch.object(actor, "limits", return_value=(max_rows, max_features))
    return actor


def test_tabpfn_subsamples_to_the_limit_it_will_actually_be_held_to(mocker: Mock) -> None:
    actor = tabpfn_actor(mocker, max_rows=50, max_features=10)

    prepared = actor.prepare_data(pd.DataFrame({"a": range(200), "b": range(200)}))

    assert len(prepared) == 50
    assert actor.run_metadata == {"training_rows": 50, "row_limit": 50}


def test_tabpfn_leaves_a_dataset_within_the_limit_alone(mocker: Mock) -> None:
    actor = tabpfn_actor(mocker, max_rows=50, max_features=10)
    data = pd.DataFrame({"a": range(20), "b": range(20)})

    assert len(actor.prepare_data(data)) == 20
    assert actor.run_metadata == {"training_rows": 20, "row_limit": 50}


@pytest.mark.parametrize(
    ("values", "counts"),
    [([np.nan, 1.0], "1 NaN and 0 infinite"), ([np.inf, -np.inf], "0 NaN and 2 infinite")],
)
def test_tabpfn_rejects_nonfinite_final_output(values: list[float], counts: str, mocker: Mock) -> None:
    actor = tabpfn_actor(mocker, max_rows=50, max_features=10)
    mocker.patch("privacypark.generators.actors.tabpfn._bounded_tabpfn_sampling", return_value=nullcontext())
    model = Mock()
    model.generate_synthetic_data.return_value.cpu.return_value.numpy.return_value = np.array(values).reshape(-1, 1)

    with pytest.raises(PrivacyParkError, match=counts):
        actor.generate(model, len(values))


def test_tabpfn_refuses_too_many_features_with_our_own_message(mocker: Mock) -> None:
    actor = tabpfn_actor(mocker, max_rows=50, max_features=2)

    with pytest.raises(ValueError, match=r"TabPFN accepts at most 2 features.*has 3"):
        actor.prepare_data(pd.DataFrame({"a": [1], "b": [2], "c": [3]}))


@pytest.mark.parametrize(
    ("provider", "section"),
    [("privatepgm", {"model_params": {"epsilon": 1.0, "epslion": 1e-6}}), ("rap", {"fit_params": {"epslion": 1.0}})],
)
def test_misspelled_privacy_parameters_fail_before_a_worker_starts(provider: str, section: dict) -> None:
    with pytest.raises(UnknownParameterError, match="epslion"):
        actor_class(provider)("mock_model", **section)


def _rapsoftmax_actor(mocker: Mock, **fit_params: object) -> tuple[Any, Mock, Mock]:
    actor = actor_class("rap")("rapsoftmax", fit_params=fit_params)
    model = model_instance(actor)
    mocker.patch.object(actor, "build_model", return_value=model)
    model.generator = Mock()
    query_manager = Mock()
    query_manager.workload_idxs = [(0, 1)] * 20
    mocker.patch.object(model, "prepare_model", return_value=(Mock(), query_manager, {"lr": 0.1}))
    budget = mocker.patch("privacypark.vendors.rap.get_per_round_budget_zCDP", return_value=(0.2, 0.3))
    return actor, query_manager, budget


def test_rapsoftmax_uses_privacy_parameters(sample_dataframe: pd.DataFrame, mocker: Mock) -> None:
    actor, query_manager, budget = _rapsoftmax_actor(mocker, epsilon=2.0, delta=3e-6, T=7)
    answers = query_manager.get_answers.return_value
    algorithm = mocker.patch("privacypark.vendors.rap.IterAlgoRAPSoftmax")

    actor.fit_model(sample_dataframe)

    budget.assert_called_once_with(2.0, 3e-6, 14, alpha=0.5)
    algorithm.return_value.fit.assert_called_once_with(answers.to.return_value)


@pytest.mark.parametrize("model_name", ["dpautogan", "pategan", "wgan", "tablediffusion"])
def test_tablediffusion_passes_privacy_parameters(
    model_name: str, sample_dataframe: pd.DataFrame, mocker: Mock, mock_tablediffusion_processor: Mock
) -> None:
    class TableDiffusionModel(MockModel):
        def fit(self, df, *, n_epochs, epsilon):
            self.fit_kwargs = {"n_epochs": n_epochs, "epsilon": epsilon}

    actor = actor_class("tablediffusion")(
        model_name, model_params={"epoch_target": 2, "epsilon_target": 3.0, "delta": 4e-6}
    )
    mocker.patch.object(actor, "_get_model_cls", return_value=TableDiffusionModel)

    model = actor.fit_model(sample_dataframe.rename(columns={"col1": "minmax__col1", "col2": "ordinal__col2"}))

    assert (model.init_kwargs["epsilon_target"], model.init_kwargs["delta"]) == (3.0, 4e-6)
    assert model.fit_kwargs["epsilon"] == 3.0


def test_tablediffusion_refuses_to_fit_without_a_configured_budget(
    sample_dataframe: pd.DataFrame, mocker: Mock
) -> None:
    """An omitted epsilon_target must stop the run, not train a model with no DP."""
    actor = actor_class("tablediffusion")("tablediffusion", model_params={"epoch_target": 2})
    mocker.patch.object(actor, "_get_model_cls", return_value=MockModel)

    with pytest.raises(ValueError, match="set 'epsilon_target' in model_params"):
        actor.fit_model(sample_dataframe)


def test_tablediffusion_accepts_an_explicitly_disabled_budget(sample_dataframe: pd.DataFrame, mocker: Mock) -> None:
    """`epsilon_target: null` is the documented opt-out for the non-private baselines."""
    actor = actor_class("tablediffusion")("tablediffusion", model_params={"epoch_target": 2, "epsilon_target": None})
    mocker.patch.object(actor, "_get_model_cls", return_value=MockModel)

    model = actor.fit_model(sample_dataframe)

    assert model.fit_kwargs["epsilon"] is None


def test_tablediffusion_passes_discrete_columns_as_objects_and_restores_their_types(mocker: Mock) -> None:
    """Pass discrete columns as objects for training and restore their types in generated data."""

    class TableDiffusionModel(MockModel):
        def fit(self, df, *, n_epochs, epsilon, discrete_columns):
            self.data = df
            self.discrete_columns = discrete_columns

        def sample(self, *, n):
            # Match the library by keeping the column types used during training
            return self.data.sample(n, replace=True, random_state=0)

    data = pd.DataFrame({"code": [0, 1, 2, 1], "flag": [True, False, True, True], "value": [0.1, 0.5, 0.2, 0.9]})
    actor = actor_class("tablediffusion")("tablediffusion", model_params={"epoch_target": 2, "epsilon_target": 1.0})
    mocker.patch.object(actor, "_get_model_cls", return_value=TableDiffusionModel)

    model = actor.fit_model(data)
    generated = actor.generate(model, 5)

    assert model.discrete_columns == ["code", "flag"]
    assert model.data.dtypes.to_dict() == {"code": object, "flag": object, "value": np.float64}
    pd.testing.assert_series_equal(generated.dtypes, data.dtypes)


@pytest.mark.parametrize("model_name", ["pategan", "wgan", "dpautogan"])
def test_tablediffusion_raw_array_generation_preserves_constant_columns(
    model_name: str, mocker: Mock, mock_tablediffusion_processor: Mock
) -> None:
    class RawArrayModel(MockModel):
        def fit(self, data, *, n_epochs, epsilon):
            assert isinstance(data, np.ndarray)
            self.data = data

        def sample(self, *, n):
            return np.ones((n, self.data.shape[1]))

    data = pd.DataFrame({"ordinal__level": [1, 1], "minmax__value": [10.0, 20.0]})
    actor = actor_class("tablediffusion")(model_name, model_params={"epsilon_target": 1.0})
    mocker.patch.object(actor, "_get_model_cls", return_value=RawArrayModel)

    model = actor.fit_model(data)
    generated = actor.generate(model, 128)

    expected = pd.DataFrame({"ordinal__level": np.ones(128), "minmax__value": np.full(128, 20.0)})
    pd.testing.assert_frame_equal(generated, expected)


@pytest.mark.parametrize("model_name", ["wgan", "dpautogan"])
def test_tablediffusion_tensor_samples_keep_training_columns(
    model_name: str, mocker: Mock, mock_tablediffusion_processor: Mock
) -> None:
    import torch

    class TensorModel(MockModel):
        def sample(self, *, n):
            return torch.tensor([[0.25, 0.75]], requires_grad=True).repeat(n, 1)

    data = pd.DataFrame({"minmax__first": [10.0, 20.0], "minmax__second": [-2.0, 2.0]})
    actor = actor_class("tablediffusion")(model_name, model_params={"epsilon_target": 1.0})
    mocker.patch.object(actor, "_get_model_cls", return_value=TensorModel)

    model = actor.fit_model(data)
    generated = actor.generate(model, 3)

    expected = pd.DataFrame({"minmax__first": [12.5] * 3, "minmax__second": [1.0] * 3}, dtype=np.float32)
    pd.testing.assert_frame_equal(generated, expected)


@pytest.mark.parametrize("model_name", ["pategan", "wgan", "dpautogan"])
@pytest.mark.parametrize("categorical_prefix", ["ordinal", "nominal_as_ordinal", "passthrough"])
@pytest.mark.parametrize("missing_code", [False, True])
def test_tablediffusion_raw_arrays_encode_categories_and_decode_highest_scores(
    model_name: str, categorical_prefix: str, missing_code: bool, mocker: Mock, mock_tablediffusion_processor: Mock
) -> None:
    codes = np.arange(4, dtype=float) - int(missing_code)
    category_column = f"{categorical_prefix}__label"
    data = pd.DataFrame({"count": [10, 20, 30, 40], category_column: codes})

    class RawArrayModel(MockModel):
        def fit(self, data, *, n_epochs, epsilon):
            self.data = data

        def sample(self, *, n):
            # Each category has the highest score in one row.
            scores = np.eye(4) * 1.1 - 0.8
            return np.column_stack((np.full(n, 0.5), scores))

    actor = actor_class("tablediffusion")(model_name, model_params={"epsilon_target": 1.0})
    mocker.patch.object(actor, "_get_model_cls", return_value=RawArrayModel)

    model = actor.fit_model(data)
    generated = actor.generate(model, 4)

    mock_tablediffusion_processor.assert_called_once_with([("count", "numerical"), (category_column, "categorical")])
    assert isinstance(model.data, np.ndarray)
    assert model.data.shape == (4, 5)
    np.testing.assert_array_equal(model.data[:, 1:], np.eye(4))
    np.testing.assert_allclose(model.data[:, 0], [0, 1 / 3, 2 / 3, 1])
    expected = pd.DataFrame({"count": [25.0] * 4, category_column: codes})
    pd.testing.assert_frame_equal(generated, expected)


def test_sdv_actor_sets_column_types_without_guessing(mocker: Mock) -> None:
    metadata = Mock()
    metadata_class = Mock()
    metadata_class.load_from_dict.return_value = metadata
    mocker.patch.dict(sys.modules, {"sdv.metadata": Mock(Metadata=metadata_class)})
    actor = actor_class("sdv")("mock_model")
    mocker.patch.object(actor, "_get_model_cls", return_value=Mock())
    data = pd.DataFrame(
        {
            "customer_id": ["A-1", "B-2", "C-3"],
            "event_date": ["2025-01-01", "2025-01-02", "2025-01-03"],
            "value": [1.0, 2.0, 3.0],
        }
    )

    actor.fit_model(data)

    metadata_class.load_from_dict.assert_called_once_with(
        {
            "columns": {
                "customer_id": {"sdtype": "categorical"},
                "event_date": {"sdtype": "categorical"},
                "value": {"sdtype": "numerical"},
            }
        }
    )
    metadata_class.detect_from_dataframe.assert_not_called()


BUILD_DEFAULTS = {
    "tablediffusion": {"epoch_target": 100, "mlflow_logging": False},
    "begreat": {"llm": "distilgpt2", "save_strategy": "no"},
    "realtabformer": {"epochs": 100, "save_total_limit": 1, "model_type": "mock_model", "numeric_max_len": 10},
    "mostlyai": {"max_training_time": 360.0, "verbose": 1},
    "dpmm": {
        "epsilon": 0.9,
        "proc_epsilon": 0.1,
        "delta": 1e-5,
        "n_jobs": 2,
        "max_model_size": None,
        "compress": True,
    },
}
MODEL_PARAMS = {"privatepgm": {"epsilon": 1.0, "delta": 1e-9}, "dpmm": {"epsilon": 1.0}}


@pytest.mark.parametrize("provider", PROVIDERS)
def test_providers_build_model_from_model_params(provider: str, mocker: Mock) -> None:
    model_params = MODEL_PARAMS.get(provider, {"extra_model": "val"})
    actor = actor_class(provider)("mock_model", model_params=model_params)
    mocker.patch.object(actor, "_get_model_cls", return_value=MockModel)
    if provider == "sdv":
        mocker.patch.object(actor, "generate_metadata", return_value=Mock())

    model = model_instance(actor)

    assert isinstance(model, MockModel)
    expected = {**model_params, **BUILD_DEFAULTS.get(provider, {})}
    assert {key: model.init_kwargs[key] for key in expected} == expected


class TestSmallSyntheticFileByMistake:
    class _ShortActor(AbstractActor):
        @classmethod
        def _load_models(cls):
            return {"short": object}

        def build_model(self, data, **model_params):
            return object()

        def fit(self, model, data, **fit_params) -> None:
            return None

        def generate(self, model, count: int, **gen_params) -> pd.DataFrame:
            return pd.DataFrame({"a": range(count - 2)})

    def test_warns_and_still_returns(self, caplog: pytest.LogCaptureFixture) -> None:
        actor = self._ShortActor("short")

        with caplog.at_level(logging.WARNING):
            generated = actor.generate_data(object(), 10)

        assert len(generated) == 8
        assert "returned 8 row(s), instead of 10 requested" in caplog.text

    def test_does_nothing_when_count_matches(self, caplog: pytest.LogCaptureFixture) -> None:
        class Exact(self._ShortActor):
            def generate(self, model, count: int, **gen_params) -> pd.DataFrame:
                return pd.DataFrame({"a": range(count)})

        with caplog.at_level(logging.WARNING):
            Exact("short").generate_data(object(), 10)

        assert "requested" not in caplog.text
