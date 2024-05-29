import ray
import json

from pathlib import Path


def to_iterator(obj_ids):
    while obj_ids:
        done, obj_ids = ray.wait(obj_ids)
        yield ray.get(done[0])


def log_future_exception(future, logger_name):
    try:
        future.result()
    except Exception as exc:
        import logging

        logging.getLogger(logger_name).exception(exc)


def display_progress_bar(pbar, futures, logger_name):
    import concurrent.futures

    for i in concurrent.futures.as_completed(futures):
        log_future_exception(i, logger_name)
        pbar.update(1)


def format_rep(s, rep):
    if isinstance(s, str):
        return s.format(rep=rep)
    if isinstance(s, Path):
        return Path(str(s).format(rep=rep))
    return s


def load_df(df):
    if isinstance(df, (str, Path)):
        import pandas

        return pandas.read_csv(df)
    return df


def load_int(i):
    if isinstance(i, (str, Path)):
        with open(i, "r") as valuefile:
            return int(valuefile.read())
    return i


def save_int(filename, value):
    with open(filename, "w") as valuefile:
        valuefile.write(repr(int(value)))


def seed_random(seed):
    if seed is None:
        return

    import random
    import numpy.random
    import torch.random

    random.seed(seed)
    numpy.random.seed(seed)
    torch.random.manual_seed(seed)


RANDOM_SEED = None


def deterministic(fn):
    """
    Before calling fn, seed the random number generators.

    Two extra parameters are added to fn:
    * _random_seed: The value of the seed. If not set, defaults to the RANDOM_SEED variable in this module. Seeding is skipped if neither is present.
    * _random_seed_offset: The value to add to the seed before seeding. This is useful in repetitions: pass in the repetition number here.
    """
    import functools

    @functools.wraps(fn)
    def decorated(*args, _random_seed=None, _random_seed_offset=0, **kwargs):
        _random_seed = _random_seed or RANDOM_SEED
        if _random_seed:
            seed_random(_random_seed + _random_seed_offset)
        return fn(*args, **kwargs)

    return decorated


def checkpoint(fn=None, checkpoint=None):
    """
    Call fn only if the checkpoint does not exist.

    An extra argument, _checkpoint, is added to fn.
    """
    import functools

    def decorator(fn):
        @functools.wraps(fn)
        def decorated(*args, _checkpoint, **kwargs):
            import os

            name = _checkpoint or checkpoint
            if name is None or not os.path.exists(name):
                fn(*args, **kwargs)
                if name is not None:
                    open(name, "w").close()

        return decorated

    if fn is None:
        return decorator
    return decorator(fn)


@checkpoint
def collect_reps(reps, result_path, answer, output):
    import pandas

    results = []
    for i in range(reps):
        with open(format_rep(result_path, i)) as f:
            result = json.load(f)
        
        df = pandas.DataFrame(result, index=[i])
        df["bit_true"] = load_int(format_rep(answer, i))
        df["rep"] = i
        results.append(df)
    pandas.concat(results, ignore_index=True).to_csv(output, index=False)


@checkpoint
def collect_all(result, output, **kwargs):
    import itertools
    import pandas

    results = []
    for args in itertools.product(*kwargs.values()):
        mapping = dict(zip(kwargs.keys(), args))
        df = pandas.read_csv(str(result).format(**mapping))
        for key, val in mapping.items():
            df[key] = val
        results.append(df)
    pandas.concat(results, ignore_index=True).to_csv(output, index=False)
