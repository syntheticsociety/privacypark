import pandas as pd
import pytest


pytest.importorskip("torch", reason="RAP needs pytorch; run `pixi run -e env-tests pytest`")

from privacypark.vendors.rap import RAPSoftmaxModel
from privacypark.vendors.rap.utils import get_per_round_budget_zCDP


# Four columns with marginal=3 give C(4, 3) = 4 workloads; at samples_per_round=2 the
# algorithm runs out of workloads after ceil(4 / 2) = 2 rounds.
MAX_ROUNDS = 2
DATA = pd.DataFrame({"a": [0, 1] * 8, "b": [0, 0, 1, 1] * 4, "c": [0] * 16, "d": [1] * 16})
DOMAIN = {"a": 2, "b": 2, "c": 2, "d": 2}


def record_algo_calls(monkeypatch):
    calls = []

    class Recorder:
        def __init__(self, G, T, eps0, **kwargs):
            calls.append({"T": T, "eps0": eps0})

        def fit(self, answers):
            pass

    monkeypatch.setattr("privacypark.vendors.rap.IterAlgoRAPSoftmax", Recorder)
    return calls


def test_T_beyond_the_available_rounds_is_clipped(monkeypatch) -> None:
    calls = record_algo_calls(monkeypatch)
    model = RAPSoftmaxModel()

    with pytest.warns(UserWarning, match=rf"T=2000 exceeds the {MAX_ROUNDS} rounds .* Using T={MAX_ROUNDS} instead"):
        model.fit(DATA, epsilon=1.0, delta=1e-6, T=2000, domain=DOMAIN, device="cpu")

    assert calls[0]["T"] == MAX_ROUNDS
    # The budget must cover the rounds that run, not the 2000 requested
    expected_eps0, _ = get_per_round_budget_zCDP(1.0, 1e-6, MAX_ROUNDS * model.samples_per_round, alpha=model.alpha)
    assert calls[0]["eps0"] == pytest.approx(expected_eps0)


def test_T_defaults_to_the_available_rounds(monkeypatch, recwarn) -> None:
    calls = record_algo_calls(monkeypatch)
    model = RAPSoftmaxModel()

    model.fit(DATA, epsilon=1.0, delta=1e-6, domain=DOMAIN, device="cpu")

    assert calls[0]["T"] == MAX_ROUNDS
    assert not [w for w in recwarn if "exceeds" in str(w.message)]
