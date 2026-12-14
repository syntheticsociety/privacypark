"""Command-line interface for privacypark."""

import asyncio
import contextlib
import logging
import os
import signal
import sys

from collections.abc import Coroutine
from pathlib import Path
from typing import Annotated

import tyro

from omegaconf import OmegaConf
from tyro.conf import UseCounterAction, arg

from privacypark.core.exceptions import CheckpointConfigMismatchError, UnrecordedCheckpointsError
from privacypark.core.workflow import run_workflow
from privacypark.datatypes.workflow import structure_workflow_config


log = logging.getLogger(__name__)

SHUTDOWN_SIGNALS = (signal.SIGTERM, signal.SIGHUP)


async def run_until_signalled(workflow: Coroutine) -> None:
    """Run the workflow and stop it gracefully, terminating workers first when being shut down."""
    task = asyncio.current_task()
    assert task is not None  # always awaited from asyncio.run()
    loop = asyncio.get_running_loop()
    received: list[int] = []

    def request_shutdown(signal_number: int) -> None:
        received.append(signal_number)
        log.warning("Received %s, stopping generators before shutting down", signal.Signals(signal_number).name)
        task.cancel()

    for signal_number in SHUTDOWN_SIGNALS:
        with contextlib.suppress(NotImplementedError, RuntimeError):
            loop.add_signal_handler(signal_number, request_shutdown, signal_number)
    try:
        await workflow
    except asyncio.CancelledError:
        if not received:
            raise
        raise SystemExit(128 + received[0]) from None
    finally:
        for signal_number in SHUTDOWN_SIGNALS:
            with contextlib.suppress(NotImplementedError, RuntimeError):
                loop.remove_signal_handler(signal_number)


def confirm_manifest_override(error: CheckpointConfigMismatchError) -> bool:
    """Show the changes and require an explicit yes before replacing a manifest."""
    print(f"error: {error}", file=sys.stderr)
    print("Override the manifest and continue? [y/N] ", end="", file=sys.stderr, flush=True)
    try:
        answer = input().strip().lower()
    except (EOFError, KeyboardInterrupt):
        print(file=sys.stderr)
        sys.exit("error: Workflow cancelled; manifest was not overridden.")
    if answer not in {"y", "yes"}:
        sys.exit("error: Workflow cancelled; manifest was not overridden.")
    return True


def main(
    config: Path,
    /,
    verbose: Annotated[int, arg(aliases=["-v"]), UseCounterAction] = 0,
    rich_ui: bool = True,
    tqdm: bool = True,
    force: bool = False,
) -> None:
    """Run the workflow defined in a configuration file.

    Args:
        config: Path to the workflow configuration file.
        verbose: Verbosity level (-v for INFO, -vv for DEBUG).
        rich_ui: Displays an interactive UI.
        tqdm: Enables TQDM progress bars.
        force: Overrides manifests that no longer match provided configuration without prompting.
    """
    if not config.exists():
        sys.exit(f"error: workflow configuration file does not exist: {config}")

    # Add custom resolver for config parent folder path
    OmegaConf.register_new_resolver("config_dir", lambda: config.parent.resolve(), replace=True)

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

    workflow = run_workflow(
        cfg,
        config_path=config,
        no_rich_ui=not rich_ui,
        verbose=verbose,
        force=force,
        confirm_override=confirm_manifest_override,
    )
    try:
        asyncio.run(run_until_signalled(workflow))
    except (CheckpointConfigMismatchError, UnrecordedCheckpointsError) as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    tyro.cli(main)
