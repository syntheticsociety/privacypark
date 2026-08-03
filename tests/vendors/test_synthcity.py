import logging

import pytest

from privacypark.generators.actors.synthcity import SynthCityActor


pytest.importorskip(
    "synthcity", reason="synthcity not installed; run via `pixi run test-vendors` (env-tests-synthcity)"
)


@pytest.mark.parametrize(
    ("model_name", "model_params", "target", "expected"),
    [
        ("aim", {"epsilon": 2.0, "delta": 3e-6}, None, {"epsilon": 2.0, "delta": 3e-6}),
        ("dpgan", {"epsilon": 2.0, "delta": 3e-6, "n_iter": 1}, None, {"dp_epsilon": 2.0, "dp_delta": 3e-6}),
        ("pategan", {"epsilon": 2.0, "delta": 3e-6, "n_iter": 1}, "model", {"epsilon": 2.0}),
        ("privbayes", {"epsilon": 2.0}, None, {"epsilon": 2.0}),
    ],
)
def test_models_store_privacy_parameters(model_name, model_params, target, expected, caplog) -> None:
    actor = SynthCityActor(model_name, model_params=model_params)

    with caplog.at_level(logging.WARNING):
        model = actor.get_model_instance()
    model = getattr(model, target) if target else model

    assert {name: getattr(model, name) for name in expected} == expected
    if model_name == "pategan":
        assert model.delta is None
        assert "PATEGAN ignores delta=3e-06" in caplog.text
