from collections.abc import Callable
import functools
import inspect
import itertools
import json
import logging
from pathlib import Path
import pickle
import string
from typing import Any

import pandas as pd


log = logging.getLogger(__name__)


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


def deterministic(fn: Callable):
    """
    Before calling fn, seed the random number generators.

    Two extra parameters are added to fn:
    - _random_seed: The value of the seed. If not set, defaults to the RANDOM_SEED variable in this module. Seeding is skipped if neither is present.
    - _random_seed_offset: The value to add to the seed before seeding. This is useful in repetitions: pass in the repetition number here.
    """

    @functools.wraps(fn)
    def decorated(*args, **kwargs):
        _random_seed = kwargs.pop("_random_seed", RANDOM_SEED)
        _random_seed_offset = kwargs.pop("_random_seed_offset", 0)
        if _random_seed:
            seed_random(_random_seed + _random_seed_offset)
        return fn(*args, **kwargs)

    @functools.wraps(fn)
    async def decorated_async(*args, **kwargs):
        _random_seed = kwargs.pop("_random_seed", RANDOM_SEED)
        _random_seed_offset = kwargs.pop("_random_seed_offset", 0)
        if _random_seed:
            seed_random(_random_seed + _random_seed_offset)
        return await fn(*args, **kwargs)

    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    if "_random_seed" not in sig.parameters:
        params.append(inspect.Parameter("_random_seed", inspect.Parameter.KEYWORD_ONLY, default=None))
    if "_random_seed_offset" not in sig.parameters:
        params.append(inspect.Parameter("_random_seed_offset", inspect.Parameter.KEYWORD_ONLY, default=0))
    new_sig = sig.replace(parameters=params)

    decorated.__signature__ = new_sig
    decorated_async.__signature__ = new_sig
    fn.__signature__ = new_sig  # Workaround if needed

    return decorated_async if inspect.iscoroutinefunction(fn) else decorated


def checkpoint(
    fn: (Callable | None) = None, *, track: (str | None) = None, checkpoint_file: (str | Path | None) = None
):
    """
    Prevent redundant function execution by creating a checkpoint file. If the checkpoint file
    exists, the function is skipped; otherwise, the function runs and the checkpoint file is
    created.

    Parameters
    ----------
    track : str, optional
        Function argument that will be “tracked”, in order to generate the
        checkpoint file name.
    checkpoint : str or Path, optional
        The fixed path to the checkpoint file. If not provided, the checkpoint file name will be derived
        from the `track` argument.

    Examples
    --------
    >>> @checkpoint(track='output_path')
    ... def process_data(output_path):
    ...     # [Heavy processing]
    ...     # [Save the results to output_path]
            pass
    """
    if fn is None:
        return lambda x: checkpoint(x, track=track, checkpoint_file=checkpoint_file)

    sig = inspect.signature(fn)

    if track and track not in sig.parameters:
        msg = f"checkpoint: Argument '{track}' not found in function signature."
        raise ValueError(msg)

    # Find the index of the track parameter in the function signature
    track_param_index = next((i for i, param in enumerate(sig.parameters) if param == track), None)

    def _get_checkpoint_path(args, kwargs):
        _checkpoint = kwargs.pop("_checkpoint", None)
        if _checkpoint and track:
            raise ValueError("Cannot specify both 'track' and '_checkpoint' arguments")
        if _checkpoint:
            return _checkpoint
        if track is None:
            return checkpoint_file
        if track in kwargs:
            track_value = kwargs[track]
        elif track_param_index is not None and track_param_index < len(args):
            track_value = args[track_param_index]
        else:
            # Fallback if not found anywhere
            return checkpoint_file

        # Build path with suffix
        return Path(track_value).with_suffix(".chk")

    @functools.wraps(fn)
    async def decorated_async(*args, **kwargs):
        name = _get_checkpoint_path(args, kwargs)
        if name is None or not Path.exists(name):
            out = await fn(*args, **kwargs)
            if name is not None:
                Path(name).touch()
            return out
        return None

    @functools.wraps(fn)
    def decorated(*args, **kwargs):
        name = _get_checkpoint_path(args, kwargs)
        if name is None or not Path.exists(name):
            out = fn(*args, **kwargs)
            if name is not None:
                Path(name).touch()
            return out
        return None

    # Add the _checkpoint argument to the signature if track is not specified
    if track is None:
        params = list(sig.parameters.values())
        if "_checkpoint" not in sig.parameters:
            params.append(inspect.Parameter("_checkpoint", inspect.Parameter.KEYWORD_ONLY))
            new_sig = sig.replace(parameters=params)
            decorated_async.__signature__ = new_sig
            decorated.__signature__ = new_sig
            fn.__signature__ = new_sig

    return decorated_async if inspect.iscoroutinefunction(fn) else decorated


@checkpoint(track="output_path")
def collect_all(result_path: Path, output_path: Path, keys: dict):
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

        df_result = pd.DataFrame(result, index=[j])
        df_result[all_keys_names] = combination  # Add the keys as extra columns
        results.append(df_result)

    pd.concat(results, ignore_index=True).to_csv(output_path, index=False)


def _format_path_with_params(func, self, args, kwargs, path_template):
    """Format a path template with function parameters."""
    # Bind arguments to parameter names to make them available for path formatting
    sig = inspect.signature(func)
    bound_args = sig.bind(self, *args, **kwargs)
    bound_args.apply_defaults()

    # Extract the parameters as a dictionary for string formatting
    # Skip the first param (self) since it's not needed for the template
    params = {k: v for k, v in bound_args.arguments.items() if k != "self"}

    # Format the path template with actual parameter values
    try:
        return string.Formatter().vformat(path_template, (), params)
    except KeyError as e:
        error_message = f"Missing parameter in path template: {e}"
        raise ValueError(error_message) from e


def detect_format(file_path, file_format=None):
    if file_format is None:
        if file_path.suffix.lower() in [".pkl", ".pickle"]:
            file_format = "pickle"
        elif file_path.suffix.lower() == ".json":
            file_format = "json"
        else:
            file_format = "pickle"  # Default to pickle
    return file_format


class CheckpointManager:
    """Handles checkpoint serialization and deserialization."""

    @staticmethod
    def detect_format(file_path: Path, file_format: str | None = None) -> str:
        """Determine the format based on extension or specified format."""
        if file_format is not None:
            return file_format

        match file_path.suffix.lower():
            case ".json":
                return "json"
            case ".pkl" | ".pickle":
                return "pickle"
            case _:
                return "pickle"  # Default to pickle

    @staticmethod
    def load(file_path: Path, file_format: str | None = None) -> Any:
        """Load data from a checkpoint file."""
        fmt = CheckpointManager.detect_format(file_path, file_format)

        match fmt:
            case "json":
                return json.loads(file_path.read_text())
            case "pickle":
                return pickle.loads(file_path.read_bytes())
            case _:
                raise ValueError(f"Unsupported format: {fmt}")

    @staticmethod
    def save(data: Any, file_path: Path, file_format: str | None = None) -> None:
        """Save data to a checkpoint file."""
        fmt = CheckpointManager.detect_format(file_path, file_format)

        match fmt:
            case "json":
                file_path.write_text(json.dumps(data, indent=2))
            case "pickle":
                file_path.write_bytes(pickle.dumps(data))
            case _:
                raise ValueError(f"Unsupported format: {fmt}")


def persist_checkpoint(*, path: str | None = None, file_format: str | None = None, force: bool = False) -> Any:
    """
    Decorator that persists function results to disk and reuses them on subsequent calls.

    Parameters:
    - path: Template string for the path relative to self.output_path
           Can include parameter placeholders like "folder/{param_name}/file.pkl"
    - file_format: Override serialization format ("pickle" or "json")
           If not specified, determined from file extension
    - force: If True, always recompute regardless of cache
    """

    def decorator(func):
        @functools.wraps(func)
        async def wrapper(self, *args, **kwargs):
            if force:  # skip cache
                return await func(self, *args, **kwargs)

            # Construct full path under output_path and create parent directories
            relative_path = _format_path_with_params(func, self, args, kwargs, path)
            file_path = Path(self.output_path) / relative_path
            file_path.parent.mkdir(parents=True, exist_ok=True)

            # Check if result already exists
            if file_path.exists():
                return CheckpointManager.load(file_path, file_format)

            # Otherwise compute and save the result
            result = await func(self, *args, **kwargs)
            CheckpointManager.save(result, file_path, file_format)
            return result

        return wrapper

    return decorator
