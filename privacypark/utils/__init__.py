"""Utility functions for privacypark."""

from pathlib import Path

import pandas as pd

from .decorators import *
from .random import RANDOM_SEED, seed_random


def load_df(df: (pd.DataFrame | str | Path)) -> pd.DataFrame:
    """Load a DataFrame from a file or return it if it's already a DataFrame."""
    if isinstance(df, str | Path):
        import pandas as pd

        return pd.read_csv(df)
    return df


def load_int(i: (int | str | Path)) -> int:
    """Load an integer from a file or return it if it's already an integer."""
    if isinstance(i, str | Path):
        return int(Path(i).open().read())
    return i


def save_int(filename: str | Path, value: int) -> None:
    """Save an integer to a file."""
    with Path(filename).open("w") as valuefile:
        valuefile.write(repr(int(value)))
