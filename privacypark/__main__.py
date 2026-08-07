"""Command-line interface for privacypark."""

import asyncio
import os
import sys

from pathlib import Path
from typing import Annotated

import tyro

from omegaconf import OmegaConf
from tyro.conf import UseCounterAction, arg

from privacypark.core.workflow import run_workflow
from privacypark.datatypes.workflow import structure_workflow_config


def main(
    config: Path,
    /,
    verbose: Annotated[int, arg(aliases=["-v"]), UseCounterAction] = 0,
    rich_ui: bool = True,
    tqdm: bool = True,
) -> None:
    """Run the workflow defined in a configuration file.

    Args:
        config: Path to the workflow configuration file.
        verbose: Verbosity level (-v for INFO, -vv for DEBUG).
        rich_ui: Displays an interactive UI.
        tqdm: Enables TQDM progress bars.
    """
    if not config.exists():
        sys.exit(f"error: workflow configuration file does not exist: {config}")

    # Add custom resolver for config parent folder path
    OmegaConf.register_new_resolver("workdir", lambda: config.parent, replace=True)

    # Load workflow configuration
    dictionary_config = OmegaConf.to_container(OmegaConf.load(config), resolve=True)
    cfg = structure_workflow_config(dictionary_config)

    # Limit memory usage by jax:
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

    # Limit excessive logging from tqdm
    os.environ["TQDM_MININTERVAL"] = "5"
    os.environ["TQDM_DELAY"] = "2"
    os.environ["TQDM_DYNAMIC_NCOLS"] = "1"
    if not tqdm:
        # Disable TQDM progress bar
        os.environ["TQDM_DISABLE"] = "1"

    asyncio.run(run_workflow(cfg, config_path=config, no_rich_ui=not rich_ui, verbose=verbose))


if __name__ == "__main__":
    tyro.cli(main)
