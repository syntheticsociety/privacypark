from __future__ import annotations

from pathlib import Path
from typing import Any

from attrs import Factory, define, field
from attrs.validators import ge, optional
from cattrs import Converter


# Module-level converter: prefer_attrib_converters=True makes cattrs pass raw
# values straight into attrs' __init__, so field converters (e.g. _expand_glob
# on Dataset) handle type mismatches like YAML's `str` -> `list[Path]`.
converter = Converter(prefer_attrib_converters=True)


def _expand_glob(value: str | list[str | Path]) -> list[Path]:
    """Expand a glob pattern (or list of patterns) into a sorted list of Paths."""
    if not value:
        return []
    patterns = [value] if isinstance(value, str) else [str(v) for v in value]
    matches: list[Path] = []
    for pattern in patterns:
        p = Path(pattern)
        matches.extend(p.parent.glob(p.name))

    if not matches:
        raise ValueError(f"No files matching glob pattern(s) {patterns}")
    return sorted(matches)


@define
class Settings:
    num_cpus: int | None = field(default=None, validator=optional(ge(0)))
    # None auto-detects CUDA devices; use 0 to explicitly disable GPU scheduling
    num_gpus: int | None = field(default=None, validator=optional(ge(0)))
    seed: int | None = None
    # Opt-in strict GPU determinism: deterministic torch/cuDNN kernels in the workers (slower)
    deterministic: bool = False
    modules: list[str] = Factory(list)
    log_dir: str | None = None


@define
class Dataset:
    filename: list[Path] = field(factory=list, converter=_expand_glob)
    domain: list[Path] = field(factory=list, converter=_expand_glob)
    secret_attr: str | None = None
    secret_val: Any | None = None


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
class BaseModule:
    output_path: str
    reps: int
    synth_count: int | None = field(default=None, validator=optional(ge(0)))


@define
class GenerationModule:
    output_path: str = "./evaluation/"
    reps: int = 1
    synth_count: int | None = field(default=None, validator=optional(ge(0)))
    sample_count: int | None = field(default=None, validator=optional(ge(0)))


@define
class EvaluationModule:
    reps: int = 1
    orig_count: int | None = None
    output_path: str = "./evaluation/"


@define
class MembershipInferenceModule:
    reps: int = 1
    orig_count: int = 1000
    ref_count: int = 1000
    synth_count: int = 500
    output_path: str = "./membership_inference/"
    classifier: dict[str, Any] = Factory(dict)
    target_size: int = 1000


@define
class QueryConfig:
    k: int = 3
    count: int = 1000


@define
class AttributeInferenceModule:
    orig_count: int = 1000
    reps: int = 1
    output_path: str = "./attribute_inference/"
    queries: QueryConfig = Factory(QueryConfig)


@define
class Modules:
    evaluation: EvaluationModule | None = None
    membership_inference: MembershipInferenceModule | None = None
    attribute_inference: AttributeInferenceModule | None = None
    generation: GenerationModule | None = None


@define
class WorkflowConfig:
    settings: Settings = Factory(Settings)
    dataset: Dataset = Factory(Dataset)
    generators: dict[str, Generator] = Factory(dict)
    modules: Modules = Factory(Modules)

