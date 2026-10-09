import sys

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sklearn.preprocessing import LabelBinarizer, MinMaxScaler


@pytest.fixture
def sample_dataframe() -> pd.DataFrame:
    return pd.DataFrame({"col1": [1, 2, 3], "col2": ["A", "B", "A"]})


@pytest.fixture
def mock_tablediffusion_processor(mocker, monkeypatch):
    """Use sklearn encoders here (vendor tests check the correct upstream processor)."""

    class Processor:
        def __init__(self, datatypes):
            self.datatypes = datatypes

        def fit(self, data):
            self.encoders = {}
            self.widths = []
            for column, datatype in self.datatypes:
                encoder = LabelBinarizer() if datatype == "categorical" else MinMaxScaler()
                self.widths.append(encoder.fit_transform(data[[column]]).shape[1])
                self.encoders[column] = encoder
            return self

        def transform(self, data):
            return np.concatenate(
                [encoder.transform(data[[column]]) for column, encoder in self.encoders.items()],
                axis=1,
            )

        def inverse_transform(self, data):
            blocks = np.split(np.asarray(data), np.cumsum(self.widths)[:-1], axis=1)
            columns = [
                encoder.inverse_transform(block).reshape(-1, 1)
                for encoder, block in zip(self.encoders.values(), blocks, strict=True)
            ]
            return pd.DataFrame(np.concatenate(columns, axis=1), columns=list(self.encoders))

    constructor = mocker.Mock(side_effect=Processor)
    monkeypatch.setitem(sys.modules, "utilities.data_utils", SimpleNamespace(DataProcessor=constructor))
    return constructor
