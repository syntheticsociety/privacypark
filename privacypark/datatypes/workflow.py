from __future__ import annotations

import contextlib
import glob

from functools import partial
from pathlib import Path
from typing import Any

from attrs import Factory, define, field
from attrs.converters import to_bool
from attrs.validators import ge, optional
from cattrs import Converter, transform_error
from cattrs.errors import BaseValidationError
from cattrs.v import format_exception


# Module-level converter:
# - prefer_attrib_converters=True so that cattrs pass raw values for field converters to handle type mismatches
# - forbid_extra_keys=True to catch typos and unrecognised keys
converter = Converter(prefer_attrib_converters=True, forbid_extra_keys=True)


def _structure_int(value: Any, _type: Any) -> int:
    """Strict int structuring so that `seed: 1.5` does not become `seed: 1`."""
    match value:
        case bool():
            pass  # bool is a subclass of int, but `seed: true` is a typo, not seed 1
        case int():
            return value
        case float() if value.is_integer():
            return int(value)
        case str():
            with contextlib.suppress(ValueError):
                return int(value.strip())
    raise ValueError(f"expected an integer, got {value!r}")


def _structure_bool(value: Any, _type: Any) -> bool:
    """Strict bool structuring so that `deterministic: "false"` does not become `deterministic: True`."""
    return to_bool(value.strip() if isinstance(value, str) else value)


def _structure_str(value: Any, _type: Any) -> str:
    """Strict str structuring so that `filename: ['a.csv']` does not become `filename: "['a.csv', 'b.csv']"`."""
    if isinstance(value, list | tuple | set | dict):
        raise ValueError(f"expected a string, got {type(value).__name__}")
    return value if isinstance(value, str) else str(value)


# Order matters: cattrs' list hook factory captures the element hook when it builds the
# hook for e.g. list[str], so these must be registered before anything is structured.
converter.register_structure_hook(int, _structure_int)
converter.register_structure_hook(bool, _structure_bool)
converter.register_structure_hook(str, _structure_str)


def _as_str_list(value: Any, expected: str) -> list[str]:
    """Accept a bare scalar where a list belongs.

    `modules: generation` is natural YAML, but a plain string is iterable, so cattrs used to
    store it as ['g', 'e', 'n', ...] and run_modules then tried to import a module called
    "g" -- a failure with no visible connection to the config file. A mapping is iterable
    too, so `filename: {a.csv: ...}` used to be read as the list of its keys.
    """
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list | tuple):
        return [str(item) for item in value]
    raise ValueError(f"expected {expected}, got {type(value).__name__}")


_glob_patterns = partial(_as_str_list, expected="a glob pattern or a list of glob patterns")
_module_names = partial(_as_str_list, expected="a module name or a list of module names")


def _expand_glob(value: str | list[str | Path]) -> list[Path]:
    """Expand a glob pattern (or list of patterns) into a sorted list of Paths."""
    if not value:
        return []
    patterns = _glob_patterns(value)
    # A set, because overlapping patterns ("data/*.csv", "data/train.csv") would otherwise
    # hand the same file to a generator twice
    matches = {Path(m) for pattern in patterns for m in glob.glob(pattern, recursive=True)}  # noqa: PTH207
    if not matches:
        raise ValueError(f"No files matching glob pattern(s) {patterns}")
    return sorted(matches)


@define
class Settings:
    num_cpus: int | None = field(default=None, validator=optional(ge(0)))
    num_gpus: int | None = field(default=None, validator=optional(ge(0)))  # None detects CUDA devices, 0 disables them
    seed: int | None = None
    deterministic: bool = False  # opt-in GPU determinism for torch/cuDNN (slower)
    modules: list[str] = field(factory=list, converter=_module_names)
    log_dir: str | None = None


@define
class Dataset:
    filename: list[Path] = field(factory=list, converter=_expand_glob)
    domain: list[Path] = field(factory=list, converter=_expand_glob)


def _validate_model_format(_instance, _attribute, value: str) -> None:
    if value.count(":") != 1:
        raise ValueError("model must be in the format 'module:Class'")


@define
class Generator:
    model: str = field(validator=_validate_model_format)
    model_params: dict[str, Any] = Factory(dict)
    gen_params: dict[str, Any] = Factory(dict)
    fit_params: dict[str, Any] = Factory(dict)
    name: str | None = None  # TODO: deprecate this field in the future


@define
class GenerationModule:
    output_path: str = "./evaluation/"
    reps: int = field(default=1, validator=ge(1))  # with ge(0), the workflow would succeed without any generation
    synth_count: int | None = field(default=None, validator=optional(ge(0)))
    sample_count: int | None = field(default=None, validator=optional(ge(0)))


@define
class Modules:
    generation: GenerationModule | None = None


@define
class WorkflowConfig:
    settings: Settings = Factory(Settings)
    dataset: Dataset = Factory(Dataset)
    generators: dict[str, Generator] = Factory(dict)
    modules: Modules = Factory(Modules)


def _reason(exc: BaseException, type_: type | None) -> str:
    if isinstance(exc, ValueError) and str(exc):
        return str(exc)
    return format_exception(exc, type_)


def structure_workflow_config(data: Any) -> WorkflowConfig:
    """Structure a workflow configuration."""
    try:
        return converter.structure(data, WorkflowConfig)
    except BaseValidationError as exc:
        details = "\n".join(f"  - {e}" for e in transform_error(exc, format_exception=_reason))
        raise ValueError(f"Invalid workflow configuration:\n{details}") from exc
