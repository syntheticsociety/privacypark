from __future__ import annotations

import glob
import logging

from functools import partial
from pathlib import Path
from typing import Any

from attrs import Factory, define, field, fields
from attrs.validators import ge, gt, le, lt, optional
from cattrs.gen import make_dict_structure_fn, override

from .converters import converter, structure


log = logging.getLogger(__name__)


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


def _module_names(value: Any) -> list[str]:
    names = _as_str_list(value, expected="a module name or a list of module names")
    known = {attribute.name for attribute in fields(Modules)}
    return [f"modules.{name}" if name in known else name for name in names]


def _expand_glob(value: str | list[str]) -> list[Path]:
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


def _directory(value: str, *, key: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{key} expected a directory path string, got {type(value).__name__}")
    return value


@define
class Settings:
    num_cpus: int | None = field(default=None, validator=optional(ge(1)))
    num_gpus: int | None = field(default=None, validator=optional(ge(0)))  # None detects CUDA devices, 0 disables them
    # numpy.random.seed only accepts 0 <= seed < 2**32
    seed: int | None = field(default=None, validator=optional([ge(0), lt(2**32)]))
    deterministic: bool = False  # opt-in GPU determinism for torch/cuDNN (slower)
    modules: list[str] = field(factory=list, converter=_module_names)
    log_dir: str = field(default="./logs/", converter=partial(_directory, key="log_dir"))
    # Seconds a generator may run for once it starts, before it is stopped. null lets it run on
    timeout: int | None = field(default=3600, validator=optional(gt(0)))
    # Total worker attempts per generator, repetition and sample, including workflow restarts
    attempts: int = field(default=3, validator=ge(1))


def _validate_unique_stems(_instance, _attribute, value: list[Path]) -> None:
    """Validate that no two files share the same filename stem."""
    stems = [path.stem for path in value]
    if duplicates := sorted({stem for stem in stems if stems.count(stem) > 1}):
        raise ValueError(f"multiple dataset files share the same filename stem: {duplicates}; rename them")


def _validate_domain_pairing(instance: Dataset, _attribute, value: list[Path]) -> None:
    """Validate that each dataset has exactly one domain file, paired by sorted order."""
    if len(value) != len(instance.filename):
        datasets = ", ".join(path.name for path in instance.filename) or "(none)"
        domains = ", ".join(path.name for path in value) or "(none)"
        raise ValueError(
            f"'dataset.filename' matched {len(instance.filename)} file(s) but 'dataset.domain' matched "
            f"{len(value)}; each dataset needs exactly one domain. "
            f"filenames: [{datasets}]; domains: [{domains}]"
        )


@define
class Dataset:
    filename: list[Path] = field(factory=list, converter=_expand_glob, validator=_validate_unique_stems)
    domain: list[Path] = field(factory=list, converter=_expand_glob, validator=_validate_domain_pairing)


def _validate_model_format(_instance, _attribute, value: str) -> None:
    if value.count(":") != 1:
        raise ValueError(f"model must be in the format 'provider:model', but received: {value!r}")


@define
class Generator:
    model: str = field(validator=_validate_model_format)
    model_params: dict[str, Any] = Factory(dict)
    gen_params: dict[str, Any] = Factory(dict)
    fit_params: dict[str, Any] = Factory(dict)
    # Fraction of one GPU requested by each worker.
    gpu_share: float | None = field(default=None, validator=optional([ge(0), le(1)]))
    timeout: int | None = field(default=None, validator=optional(gt(0)))
    name: str | None = None  # set by the orchestrator from the key under 'generators:'


# A 'name:' key in the workflow file would be silently overwritten by the mapping key, so refuse it
converter.register_structure_hook(Generator, make_dict_structure_fn(Generator, converter, name=override(omit=True)))


@define
class GenerationModule:
    output_dir: str = field(default="./generation/", converter=partial(_directory, key="output_dir"))
    reps: int = field(default=1, validator=ge(1))  # with ge(0), the workflow would succeed without any generation
    synth_count: int | None = field(default=None, validator=optional(ge(0)))
    sample_count: int | None = field(default=None, validator=optional(ge(0)))


@define
class Modules:
    generation: GenerationModule | None = None


def _validate_modules_configured(instance: WorkflowConfig, _attribute, value: Modules) -> None:
    """Validate that every module listed in settings.modules has a corresponding configuration block."""
    known = {attribute.name for attribute in fields(Modules)}
    missing = sorted(
        short
        for name in instance.settings.modules
        if (short := name.removeprefix("modules.")) in known and getattr(value, short) is None
    )
    if missing:
        names = ", ".join(repr(name) for name in missing)
        raise ValueError(f"settings.modules runs {names}, but the matching 'modules' block is missing")


def _validate_generator_names(_instance, _attribute, value: dict[str, Any]) -> None:
    """Reject a generator name with characters that would lead to an invalid folder name."""
    offending = sorted(name for name in value if not name or name == ".." or "\\" in name or name != Path(name).name)
    if offending:
        names = ", ".join(repr(name) for name in offending)
        raise ValueError(
            f"generator name(s) {names} cannot be used as a folder. Each generator's results go "
            f"to 'rep=N/model=<name>/'. Use a plain name, for example 'privbayes' rather than "
            "'dpart/privbayes'."
        )


@define
class WorkflowConfig:
    settings: Settings = Factory(Settings)
    dataset: Dataset = Factory(Dataset)
    generators: dict[str, Generator] = field(factory=dict, validator=_validate_generator_names)
    modules: Modules = field(default=Factory(Modules), validator=_validate_modules_configured)


def structure_workflow_config(data: Any) -> WorkflowConfig:
    """Structure a workflow configuration."""
    if not isinstance(data, dict):
        kind = "nothing" if data is None else type(data).__name__
        msg = (
            f"A workflow configuration must be a mapping with keys such as 'settings', 'dataset', "
            f"'generators' and 'modules', but this file holds {kind}."
        )
        raise TypeError(msg)
    return structure(data, WorkflowConfig, "workflow configuration")
