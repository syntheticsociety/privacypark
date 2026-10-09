from unittest.mock import Mock

import pandas as pd

from privacypark.generators.actors.base import DEFAULT_DELTA
from privacypark.generators.actors.rap import RAPActor


def test_rapsoftmax_defaults_to_the_shared_delta() -> None:
    model = Mock(run_info={})

    RAPActor("rapsoftmax").fit(model, pd.DataFrame({"a": [0, 1]}), epsilon=1.0, domain={"a": 2}, device="cpu")

    assert model.fit.call_args.kwargs["delta"] == DEFAULT_DELTA


def test_rap_without_epsilon_gets_no_delta() -> None:
    model = Mock(run_info={})

    RAPActor("rap").fit(model, pd.DataFrame({"a": [0, 1]}), domain={"a": 2}, device="cpu")

    assert "delta" not in model.fit.call_args.kwargs
