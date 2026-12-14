"""Workflow execution engine for privacypark."""

from __future__ import annotations

import asyncio
import importlib
import logging
import sys

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from attrs import evolve
from rich.logging import RichHandler

from privacypark import utils
from privacypark.core.exceptions import BaseExceptionGroup, CheckpointConfigMismatchError, is_expected_failure
from privacypark.core.manifest import check_workflow_manifest
from privacypark.datatypes import WorkflowConfig
from privacypark.ui.runtime import RuntimeMonitor


if TYPE_CHECKING:
    from privacypark.ui.textual import TextualUI


# Configure logging
log = logging.getLogger(__name__)


async def _update_status(ui: TextualUI, module: str, status: str) -> None:
    await ui.dispatch_update(ui.update_status(module, status))


def _is_cancellation(error: BaseException) -> bool:
    if isinstance(error, asyncio.CancelledError):
        return True
    if isinstance(error, BaseExceptionGroup):
        return bool(error.exceptions) and all(_is_cancellation(nested) for nested in error.exceptions)
    return False


async def run_modules(cfg: WorkflowConfig, ui: TextualUI | None = None) -> None:
    """Run workflow modules."""
    seed = cfg.settings.seed
    utils.random.STRICT_DETERMINISM = cfg.settings.deterministic
    utils.random.RANDOM_SEED = seed
    if seed is not None:
        log.info("Using random seed: %s (strict determinism: %s)", seed, cfg.settings.deterministic)
        utils.seed_random(seed, strict=cfg.settings.deterministic)
    else:
        log.warning(
            "No 'settings.seed' found. The same workflow will produce different synthetic files "
            "every time. Assign a number to 'settings.seed' to make the run reproducible."
        )

    for modpath in cfg.settings.modules:
        log.info("Starting module %s", modpath)

        mod = importlib.import_module(f".{modpath}", package="privacypark")
        if ui:
            await _update_status(ui, mod.__name__, "inprogress")

        try:
            await mod.run(cfg, ui)
        except BaseException as error:  # BaseException to also catch cancelled run
            if _is_cancellation(error):  # Nothing failed, interface closed or run interrupted
                log.info("Module %s was cancelled", modpath)
                raise
            if is_expected_failure(error):
                log.error("Module %s failed: %s", modpath, error)  # noqa: TRY400 - stack adds nothing
            else:
                log.exception("Module %s failed", modpath)
            if ui:
                await _update_status(ui, mod.__name__, "failed")
            raise
        else:
            if ui:
                await _update_status(ui, mod.__name__, "complete")

        log.info("Finished module %s", modpath)


class _UILogHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        print(self.format(record), file=sys.stderr)


def setup_logging(log_dir: Path, *, textual: bool = False, verbose: int = 0) -> None:
    """Configure logging with file and console handlers."""
    # The log file always records DEBUG; --verbose only controls the console
    log_level = {0: logging.WARNING, 1: logging.INFO}.get(verbose, logging.DEBUG)
    if textual:
        console_handler: logging.Handler = _UILogHandler()
        console_handler.setLevel(log_level)
        console_handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)-8s %(message)s", datefmt="%X"))
    else:
        console_handler = RichHandler(level=log_level)

    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_handler = logging.FileHandler(log_dir / f"privacypark_{timestamp}.log")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    )
    logging.basicConfig(
        level=logging.DEBUG, format="%(message)s", datefmt="[%X]", handlers=[console_handler, file_handler]
    )

    # Silence verbose loggers
    for logger_name in ("requests", "urllib3"):
        logging.getLogger(logger_name).setLevel(logging.WARNING)


async def run_workflow(
    cfg: WorkflowConfig,
    *,
    config_path: Path,
    no_rich_ui: bool = False,
    verbose: int = 0,
    force: bool = False,
    confirm_override: Callable[[CheckpointConfigMismatchError], bool] | None = None,
) -> None:
    """Run a PrivacyPark workflow defined in a YAML configuration file."""
    config_dir = config_path.parent.resolve()
    log_dir = (config_dir / cfg.settings.log_dir).resolve()
    if generation := cfg.modules.generation:
        output_dir = (config_dir / generation.output_dir).resolve()
        cfg = evolve(cfg, modules=evolve(cfg.modules, generation=evolve(generation, output_dir=str(output_dir))))

    # Resolve manifest mismatches before starting the UI or any modules.
    check_workflow_manifest(cfg, force=force, confirm_override=confirm_override)

    if no_rich_ui:
        setup_logging(log_dir, verbose=verbose)
        await run_modules(cfg, ui=None)
        return

    from privacypark.ui.textual import TextualUI

    runtime_monitor = RuntimeMonitor()

    async def callback() -> None:
        await asyncio.sleep(0.5)
        await run_modules(cfg, ui)

    ui = TextualUI(callback, monitor=runtime_monitor)
    setup_logging(log_dir, textual=True, verbose=verbose)
    try:
        await ui.run_async()
    finally:
        await ui.wait_for_callback()

    if ui.callback_error is not None:
        raise ui.callback_error
