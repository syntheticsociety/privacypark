"""cattrs converter for domain and workflow configuration."""

from __future__ import annotations

import contextlib

from enum import Enum
from typing import Any, TypeVar

from attrs.converters import to_bool
from cattrs import Converter, transform_error
from cattrs.errors import BaseValidationError
from cattrs.v import format_exception


T = TypeVar("T")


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


def _structure_str(value: Any, type_: Any) -> Any:
    """Strict str structuring so that `filename: ['a.csv']` does not become `filename: "['a.csv', 'b.csv']"`."""
    if isinstance(type_, type) and issubclass(type_, Enum):
        return type_(value)
    if isinstance(value, list | tuple | set | dict):
        raise ValueError(f"expected a string, got {type(value).__name__}")
    return value if isinstance(value, str) else str(value)


converter.register_structure_hook(int, _structure_int)
converter.register_structure_hook(bool, _structure_bool)
converter.register_structure_hook(str, _structure_str)


def _reason(exc: BaseException, type_: type | None) -> str:
    if isinstance(exc, ValueError) and str(exc):
        return str(exc)
    return format_exception(exc, type_)


def structure(data: Any, cls: type[T], label: str) -> T:
    """Structure `data` into `cls` with formatted validation errors raised if the data is invalid."""
    try:
        return converter.structure(data, cls)
    except BaseValidationError as exc:
        details = "\n".join(f"  - {e}" for e in transform_error(exc, format_exception=_reason))
        raise ValueError(f"Invalid {label}:\n{details}") from exc
