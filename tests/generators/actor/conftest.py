import pandas as pd
import pytest


@pytest.fixture
def sample_dataframe() -> pd.DataFrame:
    return pd.DataFrame({"col1": [1, 2, 3], "col2": ["A", "B", "A"]})
