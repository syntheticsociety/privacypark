import pandas as pd
import pytest

from .helpers import make_actor


@pytest.mark.parametrize(
    ("column", "expected"),
    [
        (pd.Series([1.5, 2.5]), "numerical"),
        (pd.Series([True, False]), "boolean"),
        (pd.Series(["a", "b"], dtype="object"), "categorical"),
        (pd.Series(["a", "b"], dtype="category"), "categorical"),
    ],
)
def test_real_sdv_metadata_accepts_the_inferred_types(column, expected):
    actor = make_actor("sdv", "GaussianCopulaSynthesizer")

    metadata = actor.generate_metadata(pd.DataFrame({"col": column}))

    assert metadata.tables["table"].columns["col"]["sdtype"] == expected


def test_metadata_rejects_unsupported_dtypes():
    actor = make_actor("sdv", "GaussianCopulaSynthesizer")
    data = pd.DataFrame({"when": pd.to_datetime(["2024-01-01", "2024-01-02"])})

    with pytest.raises(TypeError, match="Unsupported column type"):
        actor.generate_metadata(data)
