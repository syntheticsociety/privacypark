"""Record the configuration a run started from, so privacypark can refuse to resume a run that changed it."""

from __future__ import annotations

import hashlib
import json
import logging
import platform

from collections.abc import Callable
from pathlib import Path
from typing import Any

from privacypark.core.exceptions import CheckpointConfigMismatchError, PrivacyParkError, UnrecordedCheckpointsError
from privacypark.datatypes import WorkflowConfig
from privacypark.datatypes.converters import converter
from privacypark.generators.registry import GeneratorRegistry


log = logging.getLogger(__name__)

MANIFEST_NAME = "workflow.manifest.json"
_PREPROCESSING_VERSION = 1  # Bump when making breaking changes on preprocessing
_IGNORED_SETTINGS = frozenset({"num_cpus", "num_gpus", "log_dir", "modules", "timeout", "attempts"})
_IGNORED_GENERATOR_FIELDS = frozenset({"gpu_share", "timeout"})
_IGNORED_MODULE_FIELDS = frozenset({"reps"})


def _domain_digest(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _dataset_size(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except OSError:
        return None


def fingerprint(cfg: WorkflowConfig) -> dict[str, Any]:
    """Return a small representation of the configuration and inputs that affect checkpoints."""
    config = converter.unstructure(cfg)
    config["preprocessing_version"] = _PREPROCESSING_VERSION
    config["settings"] = {key: value for key, value in config["settings"].items() if key not in _IGNORED_SETTINGS}
    for name, generator in config["generators"].items():
        for ignored in _IGNORED_GENERATOR_FIELDS:
            generator.pop(ignored, None)
        # Running on CPU instead of GPU can change the pixi environment and with it the generated results
        generator["cpu_only"] = GeneratorRegistry.resolve_config(cfg.generators[name])[0].num_gpus == 0
    config["modules"] = {
        name: module if module is None else {k: v for k, v in module.items() if k not in _IGNORED_MODULE_FIELDS}
        for name, module in config["modules"].items()
    }
    config["dataset_contents"] = {
        "domain_digests": {str(path): _domain_digest(path) for path in cfg.dataset.domain},
        "dataset_sizes": {str(path): _dataset_size(path) for path in cfg.dataset.filename},
    }
    return config


def _environment_versions() -> dict[str, str]:
    import privacypark

    return {"privacypark": privacypark.__version__, "python": platform.python_version()}


def manifest_paths(cfg: WorkflowConfig) -> list[Path]:
    """Return the manifest file for each configured module that writes checkpoints."""
    modules = converter.unstructure(cfg)["modules"]
    return [Path(module["output_path"]) / MANIFEST_NAME for module in modules.values() if module]


def _differences(recorded: Any, current: Any, path: str = "") -> list[str]:
    """List every setting that differs, as "some.key: old -> new"."""
    if isinstance(recorded, dict) and isinstance(current, dict):
        differences = []
        for key in sorted(set(recorded) | set(current)):
            where = f"{path}.{key}" if path else str(key)
            if key not in recorded:
                differences.append(f"{where}: added ({current[key]!r})")
            elif key not in current:
                differences.append(f"{where}: removed (was {recorded[key]!r})")
            else:
                differences.extend(_differences(recorded[key], current[key], where))
        return differences
    if recorded != current:
        return [f"{path or 'configuration'}: {recorded!r} -> {current!r}"]
    return []


def _recorded(manifest_path: Path) -> Any:
    """Return the configuration recorded in the manifest, or None when there is nothing to compare against."""
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def check_workflow_manifest(
    cfg: WorkflowConfig,
    *,
    force: bool = False,
    confirm_override: Callable[[CheckpointConfigMismatchError], bool] | None = None,
) -> None:
    """Record the configuration next to the checkpoints, or refuse to run when it no longer matches.

    With ``force``, override manifests that no longer match the current configuration.
    Otherwise, an optional callback can confirm each override before it is written.

    Raises:
        PrivacyParkError: the preprocessing version is missing or different.
        CheckpointConfigMismatchError: the recorded configuration differs from this one.
        UnrecordedCheckpointsError: results already exist but no manifest says what produced them.
    """
    current = fingerprint(cfg)
    environment = _environment_versions()

    for manifest_path in manifest_paths(cfg):
        recorded = _recorded(manifest_path)
        if recorded is not None:
            recorded_version = recorded.get("preprocessing_version", "unrecorded")
            if recorded_version != _PREPROCESSING_VERSION:
                raise PrivacyParkError(
                    f"{manifest_path} records preprocessing version {recorded_version!r}; "
                    f"expected {_PREPROCESSING_VERSION}. These checkpoints cannot be reused, even with --force. "
                    f"Choose a new output directory, or delete {manifest_path.parent} and rerun."
                )
            # We warn if the environment changes, instead of invalidating the checkpoints
            was = recorded.pop("environment", None)
            if differences := _differences(recorded, current):
                error = CheckpointConfigMismatchError(manifest_path, differences)
                if not force and (confirm_override is None or not confirm_override(error)):
                    raise error
                if force:
                    log.warning("%s -- rewriting the manifest because --force was provided", error)
                else:
                    log.info("Rewriting %s after confirmation", manifest_path)
                manifest_path.write_text(
                    json.dumps({**current, "environment": environment}, indent=2, sort_keys=True), encoding="utf-8"
                )
                continue
            if was is not None and was != environment:
                log.warning(
                    "%s records results produced with %s, and this run uses %s. The same "
                    "configuration and seed can give different numbers across versions.",
                    manifest_path,
                    was,
                    environment,
                )
            continue

        output_path = manifest_path.parent
        if output_path.exists() and any(entry.name != MANIFEST_NAME for entry in output_path.iterdir()):
            raise UnrecordedCheckpointsError(manifest_path)

        output_path.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps({**current, "environment": environment}, indent=2, sort_keys=True), encoding="utf-8"
        )
