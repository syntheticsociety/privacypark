import os

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _run_in_a_scratch_directory(tmp_path: Path):
    """Run every vendor test from a temporary directory."""
    original = Path.cwd()
    os.chdir(tmp_path)
    try:
        yield tmp_path
    finally:
        os.chdir(original)
