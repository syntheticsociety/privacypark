from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sklearn.preprocessing import KBinsDiscretizer, OrdinalEncoder

from privacypark.generators.preprocessing import get_bounds_from_preprocessor

from .abstract import AbstractActorTest


pytest.importorskip("dpart", reason="dpart not installed; run via `pixi run test-vendors` (env-tests-dpart)")


class TestDPartActor(AbstractActorTest):
    """Test suite for DPartActor."""

    provider = "dpart"

    @pytest.fixture(
        params=[
            ("privbayes", {"epsilon": 0.1}),
            ("privbayes", {"epsilon": 1000.0}),
            ("dpsynthpop", {"epsilon": 0.1}),
            ("dpsynthpop", {"epsilon": 1000.0}),
            ("independent", {}),
        ]
    )
    def actor(self, request):
        model_name, model_params = request.param
        return self.create_actor(model_name, model_params=model_params)

    @pytest.mark.parametrize(
        ("model_name", "dependency_epsilon", "column_epsilon"),
        [("privbayes", 0.5, 0.25), ("dpsynthpop", 0, 0.5), ("independent", 0, 0.5)],
    )
    def test_models_use_epsilon_from_model_params(
        self, model_name, dependency_epsilon, column_epsilon, data_two_continuous
    ):
        actor = self.create_actor(model_name, model_params={"epsilon": 1.0})

        model = actor.fit_model(data_two_continuous)

        assert model.dep_manager.epsilon == dependency_epsilon
        assert {method.epsilon for method in model.methods.values()} == {column_epsilon}

    def test_dpart_receives_each_columns_actual_bin_bounds(self):
        data = pd.DataFrame({"varied": [0.0, 1.0, 2.0, 3.0], "binary": [0.0, 1.0, 0.0, 1.0]})
        transformer = KBinsDiscretizer(n_bins=[4, 2], encode="ordinal", strategy="uniform").fit(data)
        columns = np.array(["kbin__varied", "kbin__binary"])
        processor = SimpleNamespace(
            transformers_=[("kbin", transformer, list(data.columns))],
            output_indices_={"kbin": slice(0, 2)},
            get_feature_names_out=lambda: columns,
        )
        encoded = pd.DataFrame(transformer.transform(data), columns=columns)
        bounds = get_bounds_from_preprocessor(encoded, processor)
        actor = self.create_actor("independent", model_params={"epsilon": 1.0})

        actor.set_bounds(bounds)
        model = actor.fit_model(encoded)

        assert model.bounds == {
            "kbin__varied": {"min": 0.0, "max": 3.0},
            "kbin__binary": {"min": 0.0, "max": 1.0},
        }

    def test_numeric_passthrough_categories_are_sorted_for_dpart(self):
        column = "passthrough__category"
        encoded = pd.DataFrame({column: pd.Series([1, 10, 2, 1], dtype="category")})
        processor = SimpleNamespace(
            transformers_=[("passthrough", "passthrough", ["category"])],
            output_indices_={"passthrough": slice(0, 1)},
            get_feature_names_out=lambda: np.array([column]),
        )
        bounds = get_bounds_from_preprocessor(encoded, processor)
        actor = self.create_actor("independent", model_params={"epsilon": 1.0})

        actor.set_bounds(bounds)
        model = actor.fit_model(encoded)

        assert model.bounds == {column: {"categories": [1, 2, 10]}}

    def test_constant_column_is_one_category_and_still_samples(self):
        """A numeric range makes DPart bin the column, then sample uniform(-inf, inf)."""
        raw = pd.DataFrame({"category": ["only"] * 4})
        transformer = OrdinalEncoder().fit(raw)
        column = "ordinal__category"
        encoded = pd.DataFrame(transformer.transform(raw), columns=[column])
        processor = SimpleNamespace(
            transformers_=[("ordinal", transformer, ["category"])],
            output_indices_={"ordinal": slice(0, 1)},
            get_feature_names_out=lambda: np.array([column]),
        )
        bounds = get_bounds_from_preprocessor(encoded, processor)
        actor = self.create_actor("independent", model_params={"epsilon": 1.0})

        actor.set_bounds(bounds)
        model = actor.fit_model(encoded)
        sampled = actor.generate(model, 5)

        assert model.bounds == {column: {"categories": [0.0]}}
        assert sampled[column].tolist() == [0.0] * 5
