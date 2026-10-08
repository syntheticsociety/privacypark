from __future__ import annotations

from unittest.mock import Mock

import pandas as pd
import pytest

from privacypark.generators.actors.synthyverse import GENERATOR_NAMES, SynthyverseActor


def test_an_empty_discrete_override_stays_empty() -> None:
    actor = SynthyverseActor("univariate")
    model = Mock()
    data = pd.DataFrame({"category": ["a", "b"], "value": [1.0, 2.0]})
    actor.prepare_data(data)

    actor.fit(model, data, discrete_features=[])

    model.fit.assert_called_once_with(data, discrete_features=[])


@pytest.mark.parametrize("name", ["tabddpm", "tabsyn"])
def test_unconditional_models_default_target_to_none(name: str, mocker: Mock) -> None:
    actor = SynthyverseActor(name, seed=7)
    data = actor.prepare_data(pd.DataFrame({"value": [1.0, 2.0]}))
    model_cls = mocker.patch.object(actor, "_get_model_cls", return_value=Mock()).return_value

    actor.build_model(data)

    model_cls.assert_called_once_with(name, target_column=None, random_state=7)


def test_explicit_none_target_preserved(mocker: Mock) -> None:
    actor = SynthyverseActor("tabddpm", seed=7)
    data = actor.prepare_data(pd.DataFrame({"value": [1.0, 2.0]}))
    resolve_column = mocker.patch.object(actor, "_resolve_column")
    model_cls = mocker.patch.object(actor, "_get_model_cls", return_value=Mock()).return_value

    actor.build_model(data, target_column=None)

    resolve_column.assert_not_called()
    model_cls.assert_called_once_with("tabddpm", target_column=None, random_state=7)


@pytest.mark.parametrize("name", ["smote", "tabddpm", "tabsyn"])
def test_configured_columns_follow_safe_names(name: str, mocker: Mock) -> None:
    actor = SynthyverseActor(name, seed=7)
    data = pd.DataFrame({"passthrough__target name": ["a", "b"], "passthrough_extra__x": [1.0, 2.0]})
    prepared = actor.prepare_data(data)
    model_cls = mocker.patch.object(actor, "_get_model_cls", return_value=Mock()).return_value

    actor.build_model(prepared, target_column="target name")

    model_cls.assert_called_once_with(name, target_column="passthrough__target_name", random_state=7)


@pytest.mark.parametrize("name", sorted(GENERATOR_NAMES - {"tabddpm", "tabsyn"}))
def test_other_target_defaults(name: str, mocker: Mock) -> None:
    actor = SynthyverseActor(name, seed=7)
    data = actor.prepare_data(pd.DataFrame({"value": [1.0, 2.0]}))
    model_cls = mocker.patch.object(actor, "_get_model_cls", return_value=Mock()).return_value

    actor.build_model(data)

    if name == "xgbddpm":
        assert model_cls.call_args.kwargs["target_column"] == "value"
        assert model_cls.call_args.kwargs["model_per_label"] is False
    else:
        assert "target_column" not in model_cls.call_args.kwargs
    assert model_cls.call_args.kwargs["random_state"] == 7


@pytest.mark.parametrize("name", ["ctgan", "tvae"])
def test_neural_models_request_a_gpu(name: str) -> None:
    from privacypark.generators.registry import GeneratorRegistry

    config, _ = GeneratorRegistry.resolve_provider(f"synthyverse:{name}")

    assert config.num_gpus == 1.0


@pytest.mark.parametrize("name", sorted(GENERATOR_NAMES))
@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize("count", [0, 1, 7])
def test_identical_rows_are_repeated(name, rows, count) -> None:
    actor = SynthyverseActor(name)
    model = Mock()
    data = pd.DataFrame(
        {"passthrough__a b": ["only"] * rows, "passthrough_extra__a_b": [3] * rows, "missing": [float("nan")] * rows},
        index=range(10, 10 + rows),
    )

    actor.fit(model, actor.prepare_data(data))
    generated = actor.generate(model, count)

    model.fit.assert_not_called()
    model.sample.assert_not_called()
    pd.testing.assert_frame_equal(generated, data.iloc[[0] * count].reset_index(drop=True))


def test_refit_clears_saved_row() -> None:
    actor = SynthyverseActor("univariate")
    model = Mock()
    data = actor.prepare_data(pd.DataFrame({"passthrough_extra__x": [1, 2]}))
    actor.fit(model, data.iloc[:1])
    actor.fit(model, data)
    model.sample.return_value = data

    pd.testing.assert_frame_equal(actor.generate(model, 2), data)
    model.sample.assert_called_once_with(2)


def test_column_types_follow_prefixes() -> None:
    actor = SynthyverseActor("univariate")
    model = Mock()
    data = actor.prepare_data(
        pd.DataFrame(
            {
                "passthrough_extra__count": [i % 3 for i in range(60)],
                "ordinal__level": [float(i) for i in range(60)],
                "passthrough__code": range(60),
            }
        )
    )

    actor.fit(model, data)

    model.fit.assert_called_once_with(data, discrete_features=["ordinal__level", "passthrough__code"])


@pytest.mark.parametrize("name", ["cdtd", "tabsyn", "tabdiff", "smote"])
def test_constant_categories_are_rejected(name) -> None:
    actor = SynthyverseActor(name)
    model = Mock()
    data = actor.prepare_data(pd.DataFrame({"passthrough__label": ["a", "a"], "passthrough_extra__x": [1, 2]}))

    with pytest.raises(ValueError, match=f"{name} requires at least one varying categorical column"):
        actor.fit(model, data)

    model.fit.assert_not_called()


@pytest.mark.parametrize("name", ["cdtd", "tabcascade", "tabsyn"])
def test_constant_continuous_columns_are_rejected(name) -> None:
    actor = SynthyverseActor(name)
    model = Mock()
    data = actor.prepare_data(pd.DataFrame({"ordinal__level": [1.0, 2.0], "passthrough_extra__x": [1, 1]}))

    with pytest.raises(ValueError, match=f"{name} requires at least one varying continuous column"):
        actor.fit(model, data)

    model.fit.assert_not_called()


def test_missing_value_counts_as_a_value() -> None:
    actor = SynthyverseActor("univariate")
    model = Mock()
    data = actor.prepare_data(pd.DataFrame({"passthrough_extra__x": [1.0, float("nan")]}))

    actor.fit(model, data)

    model.fit.assert_called_once_with(data, discrete_features=[])


def test_smote_needs_no_category_besides_target(mocker) -> None:
    actor = SynthyverseActor("smote")
    data = actor.prepare_data(pd.DataFrame({"passthrough__target name": ["a", "b"], "passthrough_extra__x": [1, 2]}))
    model = Mock()
    mocker.patch.object(actor, "_get_model_cls", return_value=Mock(return_value=model))
    actor.build_model(data, target_column="target name")

    actor.fit(model, data)
    model.fit.assert_called_once_with(data, discrete_features=["passthrough__target_name"])
    model.fit.reset_mock()

    # An explicit list of categorical columns takes precedence over their names.
    actor.fit(model, data, discrete_features=["target name", "x"])
    model.fit.assert_called_once_with(data, discrete_features=list(data.columns))


@pytest.mark.parametrize("name", ["smote", "xgbddpm"])
@pytest.mark.parametrize("value", ["only", float("nan")])
def test_constant_target_is_rejected(name, value, mocker) -> None:
    actor = SynthyverseActor(name)
    data = actor.prepare_data(
        pd.DataFrame({"passthrough__target name": [value, value], "passthrough_extra__x": [1, 2]})
    )
    get_model = mocker.patch.object(actor, "_get_model_cls")

    with pytest.raises(ValueError, match="requires a varying target_column; 'passthrough__target_name' is constant"):
        actor.build_model(data, target_column="target name")

    get_model.assert_not_called()


@pytest.mark.parametrize("name", ["smote", "xgbddpm"])
def test_constant_target_accepted_when_every_column_constant(name, mocker) -> None:
    actor = SynthyverseActor(name)
    data = pd.DataFrame({"passthrough__target name": ["only"] * 3, "passthrough_extra__x": [1] * 3})
    prepared = actor.prepare_data(data)
    mocker.patch.object(actor, "_get_model_cls", return_value=Mock())

    model = actor.build_model(prepared, target_column="target name")
    actor.fit(model, prepared)

    pd.testing.assert_frame_equal(actor.generate(model, 2), data.iloc[[0, 0]].reset_index(drop=True))


@pytest.mark.parametrize("rows", [2, 10, 24, 25])
@pytest.mark.parametrize("honest_trees", [None, True, False])
def test_synthpop_honest_trees_default(rows, honest_trees, mocker, caplog) -> None:
    actor = SynthyverseActor("synthpop")
    data = actor.prepare_data(pd.DataFrame({"passthrough_extra__x": range(rows)}))
    model_cls = mocker.patch.object(actor, "_get_model_cls", return_value=Mock()).return_value
    params = {} if honest_trees is None else {"honest_trees": honest_trees}

    with caplog.at_level("INFO"):
        actor.build_model(data, **params)

    passed_params = model_cls.call_args.kwargs
    if honest_trees is not None:
        assert passed_params["honest_trees"] is honest_trees
    elif rows < 25:
        assert passed_params["honest_trees"] is False
        assert "honest_trees=False" in caplog.text
    else:
        assert "honest_trees" not in passed_params
