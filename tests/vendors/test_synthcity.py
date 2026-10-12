from __future__ import annotations

import logging

from .helpers import make_actor, skip_unless_active
from tests.generators.actor.helpers import model_instance


pytestmark = skip_unless_active("synthcity")


def test_dpgan_stores_privacy_parameters():
    model = model_instance(make_actor("synthcity", "dpgan", {"epsilon": 2.0, "delta": 3e-6, "n_iter": 1}))

    assert (model.dp_epsilon, model.dp_delta) == (2.0, 3e-6)


def test_plugins_sample_without_strict_filtering() -> None:
    assert model_instance(make_actor("synthcity", "marginal_distributions")).strict is False


class TestUnconfiguredPrivacyBudget:
    def test_a_private_plugin_without_a_budget_says_which_default_it_will_use(self, caplog) -> None:
        actor = make_actor("synthcity", "dpgan")

        with caplog.at_level(logging.WARNING):
            model_instance(actor)

        assert "SynthCity's 'dpgan' plugin uses its default privacy budget" in caplog.text
        assert "delta=None, epsilon=1" in caplog.text

    def test_a_configured_budget_says_nothing(self, caplog) -> None:
        actor = make_actor("synthcity", "dpgan", {"epsilon": 0.5})

        with caplog.at_level(logging.WARNING):
            model_instance(actor)

        assert "uses its default privacy budget" not in caplog.text

    def test_a_plugin_with_no_budget_to_configure_says_nothing(self, caplog) -> None:
        actor = make_actor("synthcity", "marginal_distributions")

        with caplog.at_level(logging.WARNING):
            model_instance(actor)

        assert "uses its default privacy budget" not in caplog.text
