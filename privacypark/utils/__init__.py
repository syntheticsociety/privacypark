"""Utility functions for privacypark."""

from pathlib import Path

import pandas as pd

from .decorators import CheckpointManager, checkpoint, collect_all, deterministic
from .random import RANDOM_SEED, derive_seed, make_rng, seed_random


__all__ = [
    "RANDOM_SEED",
    "CheckpointManager",
    "checkpoint",
    "collect_all",
    "derive_seed",
    "deterministic",
    "load_df",
    "load_int",
    "make_rng",
    "save_int",
    "seed_random",
]


# pandas discards whitespace-only lines by default, so a record whose only column holds
# " " (or a tab) would disappear from the sample without any warning
READ_CSV_OPTIONS = {"skip_blank_lines": False}


def load_df(df: (pd.DataFrame | str | Path)) -> pd.DataFrame:
    """Load a DataFrame from a file or return it if it's already a DataFrame."""
    if isinstance(df, str | Path):
        import pandas as pd

        return pd.read_csv(df, **READ_CSV_OPTIONS)
    return df


def load_int(i: (int | str | Path)) -> int:
    """Load an integer from a file or return it if it's already an integer."""
    if isinstance(i, str | Path):
        return int(Path(i).read_text())
    return i


def save_int(filename: str | Path, value: int) -> None:
    """Save an integer to a file."""
    with Path(filename).open("w") as valuefile:
        valuefile.write(repr(value))
