import functools
import inspect
import itertools
import json
import logging
import pickle
import string

from collections.abc import Awaitable, Callable
from pathlib import Path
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
        if _random_seed is None:
            _random_seed = utils.random.RANDOM_SEED
        if _random_seed_offset is None:
            _random_seed_offset = 0
        if _random_seed is None:
            return
        log.info("Seeding random number generators with seed %i", _random_seed + _random_seed_offset)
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


def _format_path_with_params(func, obj, args, kwargs, path_template):
    """Format a path template with function parameters."""
    # Bind arguments to parameter names to make them available for path formatting
    sig = inspect.signature(func)
    # Handle instance methods (with self) and regular functions differently
    bound_args = sig.bind(*args, **kwargs) if obj is None else sig.bind(obj, *args, **kwargs)
    bound_args.apply_defaults()

    # Extract the parameters as a dictionary for string formatting
    # Skip the first param (self) for instance methods since it's not needed for the template
    params = {}
    for k, v in bound_args.arguments.items():
        if obj is not None and k == next(iter(sig.parameters.keys())):
            # Skip 'self' for instance methods
            continue
        params[k] = v

    # Format the path template with actual parameter values
    try:
        # If this is an instance method, include the object in params for formatting
        if obj is not None:
            params["self"] = obj
        return string.Formatter().vformat(path_template, (), params)
    except KeyError as e:
        error_message = f"Missing parameter in path template: {e}"
        raise ValueError(error_message) from e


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
            case ".parquet" | ".pq":
                return "parquet"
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
            case "parquet":
                return pd.read_parquet(file_path)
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
            case "parquet":
                data.to_parquet(file_path, index=False)
            case "pickle":
                file_path.write_bytes(pickle.dumps(data))
            case _:
                raise ValueError(f"Unsupported format: {fmt}")


def checkpoint(
    fn: Callable[P, T] | Callable[P, Awaitable[T]] | None = None,
    *,
    relative_path: Path | str | None = None,
    absolute_path: Path | str | None = None,
    file_format: str | None = None,
    no_reload: bool = False,
) -> Any:
    """This decorator prevents redundant function execution by checking for and creating checkpoint files.
    It can also persist and reload function results.

    Args:
        fn: The function to decorate
        relative_path: Path template for checkpoints, relative to self.output_path
        absolute_path: Absolute path template for checkpoints
        file_format: Override serialization format ("pickle", "json", "csv", or "parquet")
        no_reload: If True, doesn't reload data even if checkpoint exists (returns None)

    TODO: replace no_reload with no_return or similar

    Returns:
        Decorated function
    """
    # Handle both decorator styles: @checkpoint and @checkpoint()
    if fn is None:
        return lambda x: checkpoint(
            x,
            relative_path=relative_path,
            absolute_path=absolute_path,
            file_format=file_format,
            no_reload=no_reload,
        )

    is_coroutine = inspect.iscoroutinefunction(fn)

    # Ensure proper path configuration
    if relative_path and absolute_path:
        raise ValueError("Only one of path, relative_path, or absolute_path can be provided")

    def get_checkpoint_path(args, kwargs) -> Path:
        # Determine if this is an instance method or a regular function
        is_instance_method = inspect.ismethod(fn) or (
            inspect.signature(fn).parameters and next(iter(inspect.signature(fn).parameters.keys())) in ["self", "cls"]
        )

        if relative_path and not is_instance_method:
            raise ValueError("relative_path is only supported for instance methods")

        if is_instance_method:
            # For instance methods
            if not args:
                raise TypeError(f"{fn.__name__}() missing 1 required positional argument: 'self'")
            obj = args[0]
            func_args = args[1:]
        else:
            # For regular functions
            obj = None
            func_args = args

        # Handle different path types
        if relative_path:
            relative_path_str = _format_path_with_params(fn, obj, func_args, kwargs, relative_path)
            if obj is None or not hasattr(obj, "output_path"):
                raise ValueError(f"output_path attribute not found in the instance {obj}")
            return Path(obj.output_path) / relative_path_str

        if absolute_path:
            abs_path_str = _format_path_with_params(fn, obj, func_args, kwargs, absolute_path)
            return Path(abs_path_str)

        raise ValueError("Neither relative_path nor absolute_path provided")

    async def async_wrapper(*args, **kwargs):
        checkpoint_path = get_checkpoint_path(args, kwargs)

        # Return early if checkpoint exists and we're not forcing
        if checkpoint_path.exists():
            if no_reload or checkpoint_path.suffix == ".chk":
                return None
            return CheckpointManager.load(checkpoint_path, file_format)

        # Otherwise run the function
        result = await fn(*args, **kwargs)

        # Save checkpoint or result
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        if checkpoint_path.suffix == ".chk":
            checkpoint_path.touch()
            return None
        else:
            CheckpointManager.save(result, checkpoint_path, file_format)
            return None if no_reload else result

    def sync_wrapper(*args, **kwargs):
        # Get checkpoint path
        checkpoint_path = get_checkpoint_path(args, kwargs)

        # Return early if checkpoint exists
        if checkpoint_path.exists():
            if no_reload or checkpoint_path.suffix == ".chk":
                return None
            return CheckpointManager.load(checkpoint_path, file_format)

        # Otherwise run the function
        result = fn(*args, **kwargs)

        # Save checkpoint or result
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        if checkpoint_path.suffix == ".chk":
            checkpoint_path.touch()
            return None

        CheckpointManager.save(result, checkpoint_path, file_format)
        return None if no_reload else result

    return async_wrapper if is_coroutine else sync_wrapper


@checkpoint(absolute_path="{output_path}.chk")
def collect_all(result_path: Path, output_path: Path, keys: dict) -> None:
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
