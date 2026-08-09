import numpy as np
import pandas as pd
import pytest


pytest.importorskip("torch", reason="RAP needs pytorch; run `pixi run -e env-tests pytest`")

from privacypark.vendors.rap import RAPModel, domain_from_df


def test_fitting_a_constant_column_converges_instead_of_crashing() -> None:
    model = RAPModel()

    model.fit(pd.DataFrame({"a": [0] * 16, "b": [0] * 16}), T=2, device="cpu")

    generated = model.generate(16)
    assert len(generated) == 16
    assert generated.columns.tolist() == ["a", "b"]


def test_a_derived_domain_covers_codes_that_skip_values() -> None:
    df = pd.DataFrame({"a": [0, 5, 31], "b": [0, 1, 1]})

    domain = domain_from_df(df, warn=False)

    assert domain == {"a": 32, "b": 2}


def test_fitting_codes_that_skip_values_does_not_overflow_the_one_hot_matrix() -> None:
    rng = np.random.default_rng(0)
    model = RAPModel()
    # 8 distinct codes spread over the range 0..31, as uniform binning of a skewed column gives
    df = pd.DataFrame({"a": rng.choice([0, 3, 7, 11, 15, 19, 25, 31], 32), "b": rng.integers(0, 2, 32)})

    model.fit(df, T=2, device="cpu")

    assert len(model.generate(10)) == 10
