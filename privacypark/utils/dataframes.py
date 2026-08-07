"""Basic helpers for reading tabular datasets."""

from pathlib import Path

import pandas as pd


# pandas discards whitespace-only lines by default, so a record whose only column holds
# " " (or a tab) would disappear from the sample without any warning
READ_CSV_OPTIONS = {"skip_blank_lines": False}


def load_df(df: str | Path) -> pd.DataFrame:
    """Load a DataFrame from a CSV file."""
    return pd.read_csv(df, **READ_CSV_OPTIONS)
