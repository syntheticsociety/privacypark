from pathlib import Path

import ray

from .decorators import *


def to_iterator(obj_ids):
    while obj_ids:
        done, obj_ids = ray.wait(obj_ids)
        yield ray.get(done[0])


def load_df(df: (pd.DataFrame | str | Path)) -> pd.DataFrame:
    if isinstance(df, str | Path):
        import pandas as pd

        return pd.read_csv(df)
    return df


def load_int(i):
    if isinstance(i, str | Path):
        return int(Path(i).open().read())
    return i


def save_int(filename, value):
    with Path(filename).open("w") as valuefile:
        valuefile.write(repr(int(value)))
