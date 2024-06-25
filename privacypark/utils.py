import functools
import inspect
import itertools
import json
import os

from pathlib import Path

import pandas as pd
import ray


def to_iterator(obj_ids):
    while obj_ids:
        done, obj_ids = ray.wait(obj_ids)
        yield ray.get(done[0])


def load_df(df):
    if isinstance(df, (str, Path)):
        import pandas

        return pandas.read_csv(df)
    return df


def load_int(i):
    if isinstance(i, (str, Path)):
        with open(i) as valuefile:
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
    - _random_seed: The value of the seed. If not set, defaults to the RANDOM_SEED variable in this module. Seeding is skipped if neither is present.
    - _random_seed_offset: The value to add to the seed before seeding. This is useful in repetitions: pass in the repetition number here.
    """

    @functools.wraps(fn)
    def decorated(*args, _random_seed=None, _random_seed_offset=0, **kwargs):
        _random_seed = _random_seed or RANDOM_SEED
        if _random_seed:
            seed_random(_random_seed + _random_seed_offset)
        return fn(*args, **kwargs)
    
    # Add the _random_seed and _random_seed_offset arguments to the signature
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    params.append(inspect.Parameter("_random_seed", inspect.Parameter.KEYWORD_ONLY, default=None))
    params.append(inspect.Parameter("_random_seed_offset", inspect.Parameter.KEYWORD_ONLY, default=0))
    decorated.__signature__ = sig.replace(parameters=params)

    return decorated


def checkpoint(fn=None, checkpoint=None):
    """
    Call fn only if the checkpoint does not exist.

    An extra argument, _checkpoint, is added to fn.
    """

    def decorator(fn):
        @functools.wraps(fn)
        def decorated(*args, _checkpoint, **kwargs):
            name = _checkpoint or checkpoint
            if name is None or not os.path.exists(name):
                fn(*args, **kwargs)
                if name is not None:
                    open(name, "w").close()
        
        # Add the _checkpoint argument to the signature
        sig = inspect.signature(fn)
        params = list(sig.parameters.values())
        if "_checkpoint" not in sig.parameters:
            params.append(inspect.Parameter("_checkpoint", inspect.Parameter.KEYWORD_ONLY))
            decorated.__signature__ = sig.replace(parameters=params)

        return decorated

    if fn is None:
        return decorator
    return decorator(fn)


@checkpoint
def collect_all(result_path, output_path, keys):
    """
    Collect all results into a single CSV file.

    Args:
        result (str): The path pattern for the individual result files.
        output (str): The path for the aggregated output CSV file.
        keys (dict): A dictionary specifying the keys and their corresponding values.

    Example:
        collect_all("results/{generator}.json", "results.csv", keys={"generator": ["generator1", "generator2"]})
    """
    results = []
    
    # Generate all combinations of the keys' values
    all_keys_names = list(keys.keys())
    for j, combination in enumerate(itertools.product(*keys.values())):
        # Create a mapping of keys to the current combination of values
        mapping = dict(zip(all_keys_names, combination))

        with open(str(result_path).format(**mapping)) as f:
            result = json.load(f)
            
        df = pd.DataFrame(result, index=[j])
        df[all_keys_names] = combination  # Add the keys as extra columns

        results.append(df)

    pd.concat(results, ignore_index=True).to_csv(output_path, index=False)
