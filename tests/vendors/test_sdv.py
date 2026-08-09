import pandas as pd
import pytest

from .helpers import make_actor


@pytest.mark.parametrize(
    ("column", "expected"),
    [
        (pd.Series([1.5, 2.5]), "numerical"),
        (pd.Series([True, False]), "numerical"),
        (pd.Series(["a", "b"], dtype="object"), "categorical"),
        (pd.Series(["a", "b"], dtype="category"), "categorical"),
    ],
)
def test_real_sdv_metadata_accepts_the_inferred_types(column, expected):
    actor = make_actor("sdv", "GaussianCopulaSynthesizer")

    metadata = actor.generate_metadata(pd.DataFrame({"col": column}))

    assert metadata.tables["table"].columns["col"]["sdtype"] == expected


def test_a_bool_column_reaches_the_metadata_as_a_number():
    actor = make_actor("sdv", "GaussianCopulaSynthesizer")

    prepared = actor.prepare_data(pd.DataFrame({"flag": [True, False]}))
    metadata = actor.generate_metadata(prepared)

    assert prepared["flag"].dtype == "int64"
    assert metadata.tables["table"].columns["flag"]["sdtype"] == "numerical"
