"""Utility functions for privacypark."""

from pathlib import Path

import pandas as pd
import ray

from .decorators import *
from .logging import configure_logging, configure_ray_logging
from .random import RANDOM_SEED, seed_random


def to_iterator(obj_ids):
    """Convert ray object IDs to an iterator."""
    while obj_ids:
        done, obj_ids = ray.wait(obj_ids)
        yield ray.get(done[0])


def load_df(df: (pd.DataFrame | str | Path)) -> pd.DataFrame:
    """Load a DataFrame from a file or return it if it's already a DataFrame."""
    if isinstance(df, str | Path):
        import pandas as pd

        return pd.read_csv(df)
    return df


def load_int(i):
    """Load an integer from a file or return it if it's already an integer."""
    if isinstance(i, str | Path):
        return int(Path(i).open().read())
    return i


def save_int(filename, value):
    """Save an integer to a file."""
    with Path(filename).open("w") as valuefile:
        valuefile.write(repr(int(value)))
