from unittest.mock import Mock

import pandas as pd
import pytest

from privacypark.generators.actors.base import DEFAULT_DELTA
from privacypark.generators.actors.rappp import RAPppActor


def test_rejects_an_impossible_delta() -> None:
    with pytest.raises(ValueError, match="delta"):
        RAPppActor("rappp").fit(Mock(), pd.DataFrame({"x": range(100)}), epsilon=1.0, delta=1.0)


def test_passes_the_shared_delta_and_records_the_budget() -> None:
    model = Mock(run_info={"delta": DEFAULT_DELTA, "cdp_rho": 0.01})
    actor = RAPppActor("rappp")

    actor.fit(model, pd.DataFrame({"x": range(100)}), epsilon=1.0)

    assert model.fit.call_args.kwargs == {"epsilon": 1.0, "delta": DEFAULT_DELTA}
    assert actor.run_metadata == {"epsilon": 1.0, "delta": DEFAULT_DELTA, "cdp_rho": 0.01}


@pytest.mark.parametrize("epsilon", [0.0, -1.0])
def test_rejects_invalid_epsilon(epsilon: float) -> None:
    model = Mock(epsilon=epsilon)

    with pytest.raises(ValueError, match="epsilon"):
        RAPppActor("rappp").fit(model, pd.DataFrame({"x": [0, 1]}))

    model.fit.assert_not_called()


def test_uses_epsilon_and_default_delta() -> None:
    model = Mock(epsilon=2.0, run_info={"delta": DEFAULT_DELTA, "cdp_rho": 0.02})
    actor = RAPppActor("rappp")
    data = pd.DataFrame({"x": [0, 1]})

    actor.fit(model, data, delta=None)

    model.fit.assert_called_once_with(data, epsilon=2.0, delta=DEFAULT_DELTA)
    assert actor.run_metadata == {"epsilon": 2.0, "delta": DEFAULT_DELTA, "cdp_rho": 0.02}
