"""Regression tests for dpmm's score calibration and public domain handling."""

import numpy as np
import pandas as pd
import pytest


pytest.importorskip("dpmm")

from dpmm.models import priv_bayes
from dpmm.models.base.mbi import Dataset, Domain
from dpmm.models.priv_bayes import MI

from privacypark.generators.actors.dpmm import DPMMActor


@pytest.mark.parametrize("rows", [1, 10, 100_000])
def test_nmi_calibration(rows: int) -> None:
    DPMMActor._load_models()
    data = Dataset(pd.DataFrame({"a": np.zeros(rows), "b": np.zeros(rows)}), Domain(["a", "b"], [2, 2]))
    mechanism = priv_bayes.ExponentialMechanism(data, epsilon=0.5)

    probabilities = mechanism(np.array([0.0, 1.0]))

    assert mechanism.delta == 4.0
    assert np.log(probabilities[1] / probabilities[0]) == pytest.approx(0.5 / (2 * 2))
    assert mechanism(np.array([-1e-14, 1 + 1e-14])) == pytest.approx(probabilities)


def test_nmi_sensitivity() -> None:
    domain = Domain(["a", "b"], [2, 2])
    constant = pd.DataFrame({"a": np.zeros(1000, dtype=int), "b": np.zeros(1000, dtype=int)})
    adjacent = constant.copy()
    adjacent.iloc[-1] = 1

    assert MI(Dataset(constant, domain))(("a",), "b") == 0.0
    assert MI(Dataset(adjacent, domain))(("a",), "b") == pytest.approx(1.0)
