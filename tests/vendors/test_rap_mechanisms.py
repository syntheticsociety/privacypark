"""RAP-softmax stops once it has measured every query, instead of measuring one of them over and over."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


pytest.importorskip("torch", reason="RAP needs pytorch; run `pixi run -e env-tests pytest`")

import torch

from privacypark.vendors.rap import RAPSoftmaxModel
from privacypark.vendors.rap.algo.rap_softmax import IterAlgoRAPSoftmax
from privacypark.vendors.rap.utils import get_per_round_budget_zCDP
from privacypark.vendors.rap.utils.mechanisms import exponential_mech


def _two_binary_columns() -> pd.DataFrame:
    """Four rows over two binary columns, which give four queries in total."""
    return pd.DataFrame({"a": [0, 1, 0, 1], "b": [0, 0, 1, 1]})


@pytest.mark.parametrize("scores", [np.full(4, -np.inf), torch.full((4,), float("-inf"))])
@pytest.mark.parametrize("eps0", [0.5, 0.0])
def test_selection_refuses_when_every_query_is_measured(scores, eps0: float) -> None:
    """All scores at -inf used to pick query 0, or an index past the end, rather than saying so."""
    with pytest.raises(ValueError, match="none is left to select"):
        exponential_mech(scores, eps0, 1.0)


def test_selection_still_ignores_the_queries_already_measured() -> None:
    """Only the measured queries sit at -inf, and those must never be picked again."""
    scores = np.array([-np.inf, 0.2, -np.inf, 0.9])

    picked = {int(exponential_mech(scores.copy(), 0.5, 1.0)) for _ in range(100)}

    assert picked <= {1, 3}


def test_fitting_stops_once_every_query_is_measured(tmp_path: Path) -> None:
    """Carrying on would measure the same query every remaining round and count it many times in the loss."""
    model = RAPSoftmaxModel()
    data, qm, parts = model.prepare_model(_two_binary_columns(), {"a": 2, "b": 2}, "cpu")
    eps0, _ = get_per_round_budget_zCDP(1.0, 1e-6, 10 * 2, alpha=0.5)
    algo = IterAlgoRAPSoftmax(
        model.generator, 10, eps0, seed=0, samples_per_round=2, lr=parts["lr"], max_iters=1, default_dir=str(tmp_path)
    )

    algo.fit(qm.get_answers(data).to("cpu"))

    assert len(algo.past_query_idxs) == qm.num_queries
    assert len(set(algo.past_query_idxs.tolist())) == qm.num_queries


def test_fitting_refuses_a_budget_with_nothing_to_spend_per_round() -> None:
    """A delta of 1 leaves zero budget per round, which is random selection rather than privacy."""
    with pytest.raises(ValueError, match="no per-round privacy budget"):
        RAPSoftmaxModel().fit(_two_binary_columns(), epsilon=1.0, delta=1.0, T=5, domain={"a": 2, "b": 2}, device="cpu")
