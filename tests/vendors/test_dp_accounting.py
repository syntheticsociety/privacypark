"""Reproduce the zCDP budget arithmetic of all DP generator."""

import pytest


# importing the RAP package pulls in torch, which we don't need for such a small test
pytest.importorskip("torch", reason="RAP needs pytorch; run `pixi run -e env-tests pytest`")

from privacypark.vendors.privatepgm.cdp2adp import cdp_delta, cdp_eps, cdp_rho
from privacypark.vendors.rap.utils.cdp2adp import get_per_round_budget_zCDP


BUDGETS = [(0.05, 1e-9), (0.5, 1e-6), (2.0, 1e-5), (10.0, 1e-3)]


@pytest.mark.parametrize(("rho", "delta"), BUDGETS)
def test_rho_survives_a_round_trip_through_epsilon(rho: float, delta: float) -> None:
    assert cdp_rho(cdp_eps(rho, delta), delta) == pytest.approx(rho, rel=1e-6)


@pytest.mark.parametrize(("epsilon", "delta"), BUDGETS)
def test_the_converted_rho_buys_exactly_the_requested_delta(epsilon: float, delta: float) -> None:
    rho = cdp_rho(epsilon, delta)

    assert cdp_delta(rho, epsilon) <= delta
    assert cdp_delta(rho * 1.01, epsilon) > delta


@pytest.mark.parametrize("delta", [1.0, 2.0])
def test_a_delta_of_one_leaves_no_budget_to_spend(delta: float) -> None:
    assert cdp_rho(1.0, delta) == 0.0


@pytest.mark.parametrize(("epsilon", "delta"), BUDGETS)
@pytest.mark.parametrize("rounds", [1, 7, 2000])
def test_rap_splits_its_budget_evenly_across_rounds(epsilon: float, delta: float, rounds: int) -> None:
    eps0, rho = get_per_round_budget_zCDP(epsilon, delta, rounds)

    assert rho == cdp_rho(epsilon, delta)
    assert eps0**2 / 2 == pytest.approx(rho / rounds)


@pytest.mark.parametrize("alpha", [0.25, 0.5, 0.75])
def test_rap_charges_the_same_total_when_it_splits_each_round(alpha: float) -> None:
    rounds = 20
    eps0, rho = get_per_round_budget_zCDP(1.0, 1e-6, rounds, alpha=alpha)
    per_round = eps0**2 * (alpha**2 + (1 - alpha) ** 2) / 2

    assert per_round * rounds == pytest.approx(rho)
