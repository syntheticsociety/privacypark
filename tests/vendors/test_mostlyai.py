from __future__ import annotations

from .helpers import make_actor
from tests.generators.actor.helpers import model_instance


DP = {"max_epsilon": 3.0, "delta": 1e-5, "noise_multiplier": 1.5, "value_protection_epsilon": 1.0}


def test_the_differential_privacy_mapping_reaches_the_engine_as_its_own_config() -> None:
    actor = make_actor("mostlyai", "argn", {"max_training_time": 0.1, "differential_privacy": DP})

    model = model_instance(actor)

    from mostlyai.engine.domain import DifferentialPrivacyConfig

    config = model.differential_privacy
    assert isinstance(config, DifferentialPrivacyConfig)
    assert (config.max_epsilon, config.delta, config.noise_multiplier) == (3.0, 1e-5, 1.5)
    assert config.value_protection_epsilon == 1.0


def test_a_non_private_run_needs_no_budget() -> None:
    model = model_instance(make_actor("mostlyai", "argn", {"max_training_time": 0.1}))

    assert model.differential_privacy is None
    assert model.value_protection is True


def test_a_private_run_records_the_value_protection_epsilon() -> None:
    actor = make_actor("mostlyai", "argn", {"max_training_time": 0.1, "differential_privacy": DP})

    model_instance(actor)

    assert actor.run_metadata["value_protection_epsilon"] == 1.0
