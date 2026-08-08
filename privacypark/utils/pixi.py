"""Helpers for pixi-backed subprocess execution."""

from __future__ import annotations

import json
import logging
import subprocess
import sys

from pathlib import Path
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Iterable


log = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "pyproject.toml"


def pixi_command(env_name: str | None) -> list[str]:
    """Build the Python command prefix for a provider environment."""
    if env_name is None:
        return [sys.executable]
    return ["pixi", "run", "--manifest-path", str(MANIFEST_PATH), "--frozen", "-e", env_name, "python"]


def validate_pixi_envs(env_names: Iterable[str | None]) -> None:
    """Fail fast when a configured pixi environment is missing from the project."""
    required = sorted({name for name in env_names if name})
    if not required:
        return

    try:
        result = subprocess.run(  # noqa: S603
            ["pixi", "info", "--json", "--manifest-path", str(MANIFEST_PATH)],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"Could not list the pixi environments of {MANIFEST_PATH}: {exc.stderr.strip()}") from exc
    info = json.loads(result.stdout)
    available = {entry["name"] for entry in info.get("environments_info", [])}
    missing = [name for name in required if name not in available]
    if missing:
        missing_list = ", ".join(missing)
        available_list = ", ".join(sorted(available))
        raise ValueError(f"Missing pixi environment(s): {missing_list}. Available environments: {available_list}")
