import numpy as np
import pandas as pd
import pytest

from .helpers import make_actor, skip_unless_active


pytestmark = skip_unless_active("sdv")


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


@pytest.mark.parametrize(
    ("column_name", "expected"),
    [
        ("minmax__age", "numerical"),
        ("kbin__income", "numerical"),
        ("passthrough_extra__score", "numerical"),
        ("passthrough__race", "categorical"),
        ("nominal_onehot__race_a", "categorical"),
        ("ordinal_manual__education", "categorical"),
        ("nominal_as_ordinal_auto__state", "categorical"),
    ],
)
def test_encoder_that_made_a_column_sets_sdtype(column_name, expected):
    actor = make_actor("sdv", "GaussianCopulaSynthesizer")

    metadata = actor.generate_metadata(pd.DataFrame({column_name: [1.0, 2.0, 3.0, 9.0]}))

    assert metadata.tables["table"].columns[column_name]["sdtype"] == expected


def test_numeric_nominal_column_only_gets_codes_it_was_trained_on():
    rng = np.random.default_rng(0)
    codes = rng.choice([1.0, 2.0, 3.0, 9.0], 200)
    data = pd.DataFrame({"minmax__age": rng.uniform(0, 1, 200), "passthrough__race": codes})
    actor = make_actor("sdv", "GaussianCopulaSynthesizer")

    generated = actor.fit_and_generate(data, count=200, _random_seed=1)

    assert set(generated["passthrough__race"]) <= set(codes)
