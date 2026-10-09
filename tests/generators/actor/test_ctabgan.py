from unittest.mock import Mock

import pandas as pd
import pytest

from privacypark.generators.actors.ctabgan import CTABGANActor


DATA = pd.DataFrame(
    {
        "nominal_as_ordinal_auto__label": range(60),
        "ordinal_auto__rank": range(60),
        "minmax__value": [0.0, 1.0] * 30,
        "minmax__constant": [0.5] * 60,
    }
)


def test_declared_column_types_and_constants() -> None:
    model = Mock()

    CTABGANActor("ctabganplus").fit(model, DATA)

    model.fit.assert_called_once_with(DATA, categorical=[0, 1, 3], type={})


@pytest.mark.parametrize(
    ("problem", "expected"),
    [
        ({"Classification": "label"}, {"Classification": "nominal_as_ordinal_auto__label"}),
        ({"Regression": "value"}, {"Regression": "minmax__value"}),
        ({"Regression": "absent"}, {}),
    ],
)
def test_maps_task_target(problem, expected) -> None:
    model = Mock()

    CTABGANActor("ctabganplus").fit(model, DATA, problem_type=problem)

    assert model.fit.call_args.kwargs["type"] == expected
