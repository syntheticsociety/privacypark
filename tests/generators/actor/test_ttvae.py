from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from privacypark.generators.actors.ttvae import MIN_ROWS, TTVAEActor, adjust_batch_size


@pytest.mark.parametrize(
    ("rows", "batch_size", "expected"),
    [
        (200, 100, 100),  # two full batches: unchanged
        (201, 100, 101),  # last batch would hold one row
        (3, 2, 3),  # use one batch to avoid leaving a single row
        (7, 500, 7),  # cap the batch size at the row count
        (128, 127, 128),
    ],
)
def test_batch_size_adjustment(rows: int, batch_size: int, expected: int) -> None:
    size = adjust_batch_size(rows, batch_size)

    assert size == expected
    assert rows % size != 1


@pytest.mark.parametrize("batch_size", [-1, 0, 1])
def test_fit_rejects_small_batches(batch_size) -> None:
    model, data = _model_and_data(rows=10, batch_size=batch_size)

    with pytest.raises(ValueError, match="batch_size must be at least 2"):
        TTVAEActor("ttvae").fit(model, data)

    model.fit.assert_not_called()


def _model_and_data(rows: int, batch_size: int, *, nan_weights: bool = False):
    import torch

    model = Mock()
    model.batch_size = batch_size
    weights = torch.tensor([1.0, float("nan") if nan_weights else 2.0])
    model.encoder.parameters.return_value = [weights]
    model.decoder.parameters.return_value = [torch.ones(2)]
    data = pd.DataFrame(
        {"passthrough_extra__value": np.linspace(0, 1, rows), "passthrough__category": ["a", "b"] * (rows // 2)}
    )
    return model, data


def test_fit_passes_columns_and_batch_size() -> None:
    model, data = _model_and_data(rows=202, batch_size=201)

    TTVAEActor("ttvae").fit(model, data)

    model.fit.assert_called_once_with(data, discrete_columns=["passthrough__category"], save_path="")
    assert model.batch_size == 202


def test_fit_rejects_nan_weights() -> None:
    model, data = _model_and_data(rows=10, batch_size=5, nan_weights=True)

    with pytest.raises(RuntimeError, match="NaN or infinite weights"):
        TTVAEActor("ttvae").fit(model, data)


def test_rejects_few_rows_and_missing_values() -> None:
    actor = TTVAEActor("ttvae")

    with pytest.raises(ValueError, match=f"at least {MIN_ROWS} rows"):
        actor.prepare_data(pd.DataFrame({"passthrough_extra__value": [0.1, 0.2]}))
    with pytest.raises(ValueError, match=r"missing values.*passthrough_extra__value"):
        actor.prepare_data(pd.DataFrame({"passthrough_extra__value": [0.1, np.nan] * 5}))
