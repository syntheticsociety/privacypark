from ast import Call
from collections.abc import Awaitable, Callable
import functools
import inspect
import itertools
import json
import logging
from pathlib import Path
import pickle
import string
from typing import Any, Concatenate, ParamSpec, TypedDict, TypeVar, overload

import pandas as pd

from privacypark import utils  # TODO: Find a better way to import RANDOM_SEED
from privacypark.utils.random import seed_random


log = logging.getLogger(__name__)


T = TypeVar("T")
P = ParamSpec("P")


class DeterministicParams(TypedDict):
    _random_seed: int | None
    _random_seed_offset: int | None


@overload
def deterministic(fn: Callable[P, T]) -> Callable[Concatenate[DeterministicParams, P], T]: ...


@overload
def deterministic(fn: Callable[P, Awaitable[T]]) -> Callable[Concatenate[DeterministicParams, P], Awaitable[T]]: ...


def deterministic(fn: Callable[P, T | Awaitable[T]]) -> Callable[Concatenate[DeterministicParams, P], T | Awaitable[T]]:
    """Decorator to ensure deterministic behavior by seeding random number generators before function execution."""

    def reset_seed(_random_seed: int | None = None, _random_seed_offset: int | None = None):
        _random_seed = _random_seed or utils.random.RANDOM_SEED
        _random_seed_offset = _random_seed_offset or 0
        log.info("Seeding random number generators with seed %i", _random_seed + _random_seed_offset)
        if _random_seed:
            seed_random(_random_seed + _random_seed_offset)

    @functools.wraps(fn)
    def decorated(*args: Any, _random_seed: int | None = None, _random_seed_offset: int | None = None, **kwargs: Any):
        reset_seed(_random_seed, _random_seed_offset)
        return fn(*args, **kwargs)

    @functools.wraps(fn)
    async def decorated_async(
        *args: Any, _random_seed: int | None = None, _random_seed_offset: int | None = None, **kwargs: Any
    ):
        reset_seed(_random_seed, _random_seed_offset)
        return await fn(*args, **kwargs)  # type: ignore

    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    if "_random_seed" not in sig.parameters:
        params.append(inspect.Parameter("_random_seed", inspect.Parameter.KEYWORD_ONLY, default=None))
    if "_random_seed_offset" not in sig.parameters:
        params.append(inspect.Parameter("_random_seed_offset", inspect.Parameter.KEYWORD_ONLY, default=0))
    fn.__signature__ = sig.replace(parameters=params)

    if inspect.iscoroutinefunction(fn):
        return decorated_async
    return decorated


@overload
def checkpoint(
    fn: Callable[P, None], *, track: str | None = ..., checkpoint_file: Path | None = ...
) -> Callable[P, None]: ...


@overload
def checkpoint(
    fn: Callable[P, Awaitable[None]], *, track: str | None = ..., checkpoint_file: Path | None = ...
) -> Callable[P, Awaitable[None]]: ...


@overload
def checkpoint(fn: None = ..., *, track: str | None = ..., checkpoint_file: Path | None = ...) -> Callable: ...


def checkpoint(
    fn: (Callable[P, None] | Callable[P, Awaitable[None]] | None) = None,
    *,
    track: (str | None) = None,
    checkpoint_file: (Path | None) = None,
) -> Callable[P, None | Awaitable[None]] | Callable:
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

    def _get_checkpoint_path(args: tuple, kwargs: dict) -> Path | None:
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
    async def decorated_async(*args: P.args, **kwargs: P.kwargs):
        name = _get_checkpoint_path(args, kwargs)
        if name is None or not Path.exists(name):
            await fn(*args, **kwargs)  # type: ignore
            if name is not None:
                Path(name).touch()

    @functools.wraps(fn)
    def decorated(*args, **kwargs):
        name = _get_checkpoint_path(args, kwargs)
        if name is None or not Path.exists(name):
            fn(*args, **kwargs)
            if name is not None:
                Path(name).touch()

    # Add the _checkpoint argument to the signature if track is not specified
    if track is None:
        params = list(sig.parameters.values())
        if "_checkpoint" not in sig.parameters:
            params.append(inspect.Parameter("_checkpoint", inspect.Parameter.KEYWORD_ONLY))
            new_sig = sig.replace(parameters=params)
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
        mapping = dict(zip(all_keys_names, combination, strict=False))

        result_path_complete = Path(str(result_path).format(**mapping))
        with result_path_complete.open() as f:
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
            case ".csv":
                return "csv"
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
            case "csv":
                return pd.read_csv(file_path)
            case "json":
                return json.loads(file_path.read_text())
            case "pickle":
                return pickle.loads(file_path.read_bytes())  # noqa: S301
            case _:
                raise ValueError(f"Unsupported format: {fmt}")

    @staticmethod
    def save(data: Any, file_path: Path, file_format: str | None = None) -> None:
        """Save data to a checkpoint file."""
        fmt = CheckpointManager.detect_format(file_path, file_format)

        match fmt:
            case "csv":
                data.to_csv(file_path, index=False)
            case "json":
                file_path.write_text(json.dumps(data, indent=2))
            case "pickle":
                file_path.write_bytes(pickle.dumps(data))
            case _:
                raise ValueError(f"Unsupported format: {fmt}")


def persist_checkpoint(
    *, path: str | None = None, file_format: str | None = None, force: bool = False, no_reload: bool = False
) -> Any:
    """
    Decorator that persists function results to disk and reuses them on subsequent calls.

    Parameters:
    - path: Template string for the path relative to self.output_path
           Can include parameter placeholders like "folder/{param_name}/file.pkl"
    - file_format: Override serialization format ("pickle" or "json")
           If not specified, determined from file extension
    - force: If True, always recompute regardless of cache
    """

    def decorator(fn):
        @functools.wraps(fn)
        async def wrapper(self, *args, **kwargs):
            if force:  # skip cache
                return await fn(self, *args, **kwargs)

            # Construct full path under output_path and create parent directories
            relative_path = _format_path_with_params(fn, self, args, kwargs, path)
            file_path = Path(self.output_path) / relative_path
            file_path.parent.mkdir(parents=True, exist_ok=True)

            # Check if result already exists
            if file_path.exists():
                if no_reload:
                    return None
                return CheckpointManager.load(file_path, file_format)

            # Otherwise compute and save the result
            result = await fn(self, *args, **kwargs)
            CheckpointManager.save(result, file_path, file_format)
            return result

        return wrapper

    return decorator


def checkpoint_new(*, absolute_path: str | None = None, relative_path: str | None = None, force: bool = False):
    """Decorator that prevents redundant function execution by creating a checkpoint file."""

    if absolute_path is None and relative_path is None:
        raise ValueError("Either absolute_path or relative_path must be provided.")
    if absolute_path is not None and relative_path is not None:
        raise ValueError("Only one of absolute_path or relative_path can be provided.")

    def decorator(fn):
        @functools.wraps(fn)
        async def wrapper(self, *args, **kwargs) -> None:
            if force:  # skip cache
                return await fn(self, *args, **kwargs)

            if absolute_path:
                absolute_path_formatted = _format_path_with_params(fn, self, args, kwargs, absolute_path)
                file_path = Path(absolute_path_formatted)
            else:
                relative_path_formatted = _format_path_with_params(fn, self, args, kwargs, relative_path)
                file_path = Path(self.output_path) / relative_path_formatted

            # Assert that file extension is chk:
            if file_path.suffix != ".chk":
                raise ValueError(f"Checkpoint file {file_path} must have a .chk extension")

            file_path.parent.mkdir(parents=True, exist_ok=True)

            # Check if result already exists
            if file_path.exists() and force is False:
                return None

            # Otherwise compute and save the checkpoint file
            await fn(self, *args, **kwargs)

            # Create the checkpoint file
            file_path.touch()
            return None

        return wrapper

    return decorator
