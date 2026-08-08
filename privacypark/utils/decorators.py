import functools
import inspect
import logging
import os
import string

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, ClassVar, ParamSpec, TypeVar

import pandas as pd

from privacypark.utils import random as pp_random
from privacypark.utils.dataframes import load_df
from privacypark.utils.random import seed_random


log = logging.getLogger(__name__)


T = TypeVar("T")
P = ParamSpec("P")


def deterministic(fn: Callable[P, T]) -> Callable[..., T]:
    if inspect.iscoroutinefunction(fn):
        msg = (
            f"@deterministic cannot wrap async function {fn.__qualname__!r}: process-global "
            "seeding is unsafe across `await` boundaries. Use privacypark.utils.make_rng "
            "and pass it explicitly (e.g. pandas `random_state=`, numpy Generator) instead."
        )
        raise TypeError(msg)

    def reset_seed(_random_seed: int | None = None, _random_seed_offset: int | None = None):
        if _random_seed is None:
            _random_seed = pp_random.RANDOM_SEED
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

    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    if "_random_seed" not in sig.parameters:
        params.append(inspect.Parameter("_random_seed", inspect.Parameter.KEYWORD_ONLY, default=None))
    if "_random_seed_offset" not in sig.parameters:
        params.append(inspect.Parameter("_random_seed_offset", inspect.Parameter.KEYWORD_ONLY, default=0))
    fn.__signature__ = sig.replace(parameters=params)  # type: ignore[attr-defined]

    return decorated


def _format_path_with_params(func, obj, args, kwargs, path_template):
    """Format a path template with function parameters."""
    # Bind arguments to parameter names to make them available for path formatting
    sig = inspect.signature(func)
    bound_args = sig.bind(obj, *args, **kwargs)
    bound_args.apply_defaults()

    # Extract the parameters as a dictionary for string formatting, skipping the first
    # param (self) since the instance is exposed under its own "self" key instead
    self_param = next(iter(sig.parameters.keys()))
    params = {k: v for k, v in bound_args.arguments.items() if k != self_param}
    params["self"] = obj

    # Format the path template with actual parameter values
    try:
        return string.Formatter().vformat(path_template, (), params)
    except KeyError as e:
        error_message = f"Missing parameter in path template: {e}"
        raise ValueError(error_message) from e


class CheckpointManager:
    """Serializes and deserializes checkpointed DataFrames."""

    _EXTENSION_FORMATS: ClassVar[dict[str, str]] = {
        ".csv": "csv",
        ".parquet": "parquet",
    }

    @staticmethod
    def detect_format(file_path: Path) -> str:
        """Determine the format from the file extension."""
        fmt = CheckpointManager._EXTENSION_FORMATS.get(file_path.suffix.lower())
        if fmt is None:
            supported = ", ".join(sorted(CheckpointManager._EXTENSION_FORMATS))
            raise ValueError(f"Unsupported checkpoint extension {file_path.suffix!r} (expected one of {supported})")
        return fmt

    @staticmethod
    def load(file_path: Path) -> pd.DataFrame:
        """Load a DataFrame from a checkpoint file."""
        fmt = CheckpointManager.detect_format(file_path)
        try:
            return load_df(file_path) if fmt == "csv" else pd.read_parquet(file_path)
        except (OSError, ValueError) as exc:
            if not file_path.exists():
                raise
            raise ValueError(f"Checkpoint {file_path} cannot be read; delete it to compute it again.") from exc

    @staticmethod
    def save(data: pd.DataFrame, file_path: Path) -> None:
        """Save a DataFrame to a checkpoint file."""
        fmt = CheckpointManager.detect_format(file_path)
        temp_path = file_path.with_name(f".{file_path.name}.{os.getpid()}.part")
        try:
            if fmt == "csv":
                data.to_csv(temp_path, index=False)
            else:
                data.to_parquet(temp_path, index=False)
            temp_path.replace(file_path)
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise


def checkpoint(
    *, relative_path: Path | str, no_reload: bool = False
) -> Callable[[Callable[P, T] | Callable[P, Awaitable[T]]], Callable[..., Any]]:
    """This decorator prevents redundant function execution by checking for and creating checkpoint files.
    It can also persist and reload function results.

    Args:
        relative_path: Path template for checkpoints, relative to self.output_path
        no_reload: If True, doesn't reload data even if checkpoint exists (returns None)

    TODO: replace no_reload with no_return or similar

    Returns:
        Decorator for the method to checkpoint
    """

    def decorate(fn: Callable[P, T] | Callable[P, Awaitable[T]]) -> Callable[..., Any]:
        if next(iter(inspect.signature(fn).parameters), None) not in ("self", "cls"):
            raise ValueError(f"@checkpoint is only supported for instance methods, but {fn.__name__} is a function")

        def get_checkpoint_path(args, kwargs) -> Path:
            if not args:
                raise TypeError(f"{fn.__name__}() missing 1 required positional argument: 'self'")

            obj = args[0]
            if not hasattr(obj, "output_path"):
                raise ValueError(f"output_path attribute not found in the instance {obj}")
            return Path(obj.output_path) / _format_path_with_params(fn, obj, args[1:], kwargs, relative_path)

        @functools.wraps(fn)
        async def async_wrapper(*args, **kwargs):
            checkpoint_path = get_checkpoint_path(args, kwargs)

            # Return early if checkpoint exists and we're not forcing
            if checkpoint_path.exists():
                if no_reload or checkpoint_path.suffix == ".chk":
                    return None
                return CheckpointManager.load(checkpoint_path)

            # Otherwise run the function (guarded by the iscoroutinefunction check below)
            result = await fn(*args, **kwargs)  # type: ignore[misc]

            # Save checkpoint or result
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            if checkpoint_path.suffix == ".chk":
                checkpoint_path.touch()
                return None
            CheckpointManager.save(result, checkpoint_path)
            return None if no_reload else result

        @functools.wraps(fn)
        def sync_wrapper(*args, **kwargs):
            # Get checkpoint path
            checkpoint_path = get_checkpoint_path(args, kwargs)

            # Return early if checkpoint exists
            if checkpoint_path.exists():
                if no_reload or checkpoint_path.suffix == ".chk":
                    return None
                return CheckpointManager.load(checkpoint_path)

            # Otherwise run the function
            result = fn(*args, **kwargs)

            # Save checkpoint or result
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            if checkpoint_path.suffix == ".chk":
                checkpoint_path.touch()
                return None

            CheckpointManager.save(result, checkpoint_path)
            return None if no_reload else result

        return async_wrapper if inspect.iscoroutinefunction(fn) else sync_wrapper

    return decorate
