import numpy as np
import pandas as pd

from privacypark.generators import ctabgan_utils


def _column(values) -> pd.DataFrame:
    """One continuous column plus a category column, named the way the encoder names them."""
    return pd.DataFrame(
        {
            "minmax__value": np.asarray(values, dtype=float),
            "nominal_as_ordinal_auto__flag": np.zeros(len(values), dtype=int),
        }
    )


def test_a_column_with_a_mode_and_a_spread_is_mixed() -> None:
    rng = np.random.default_rng(0)
    values = rng.uniform(0, 1, 200)
    values[:60] = 0.5  # a mode holding 30% of the rows, 140 rows away from it

    groups = ctabgan_utils.infer_column_types(_column(values))

    assert groups["mixed"] == {0: [0.5]}


def test_a_column_whose_modes_cover_nearly_every_row_is_not_mixed() -> None:
    """CTAB-GAN cannot fit its 10-component mixture to the 3 rows outside the modes."""
    rng = np.random.default_rng(0)
    values = np.full(200, 0.5)
    values[:3] = rng.uniform(0, 1, 3)

    groups = ctabgan_utils.infer_column_types(_column(values))

    assert groups["mixed"] == {}


def test_the_threshold_is_configurable() -> None:
    rng = np.random.default_rng(0)
    values = np.full(200, 0.5)
    values[:3] = rng.uniform(0, 1, 3)

    assert ctabgan_utils.infer_column_types(_column(values), mixed_min_rows=3)["mixed"] == {0: [0.5]}
    assert ctabgan_utils.infer_column_types(_column(values), mixed_min_rows=4)["mixed"] == {}


def test_groups_never_overlap() -> None:
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {
            "minmax__spread": rng.uniform(0, 1, 100),
            "minmax__moded": np.where(rng.random(100) < 0.6, 0.25, rng.uniform(0, 1, 100)),
            "nominal_as_ordinal_auto__code": rng.integers(0, 5, 100),
            "kbin__bins": rng.integers(0, 32, 100).astype(float),
        }
    )

    groups = ctabgan_utils.infer_column_types(frame)

    assert not set(groups["categorical"]) & set(groups["mixed"])
    assert set(groups["non_categorical"]) <= set(groups["categorical"])
