"""Workflow execution engine for privacypark."""

from __future__ import annotations

import asyncio
import importlib
import logging

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from rich.logging import RichHandler

from privacypark import utils
from privacypark.core.exceptions import BaseExceptionGroup, is_expected_failure
from privacypark.core.manifest import check_workflow_manifest
from privacypark.datatypes import WorkflowConfig
from privacypark.ui.runtime import RuntimeMonitor


if TYPE_CHECKING:
    from privacypark.ui.textual import TextualUI


# Configure logging
log = logging.getLogger(__name__)


async def _update_status(ui: TextualUI, module: str, status: str) -> bool:
    return await ui.dispatch_update(ui.update_status(module, status))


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


def _add_file_handlers(log_dir: Path, timestamp: str) -> dict[str, logging.Handler]:
    """Create file handlers for privacypark logger."""
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    handler = logging.FileHandler(log_dir / f"privacypark_{timestamp}.log")
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(formatter)
    return {"privacypark": handler}


def _setup_logging_common(log_dir: Path, console_handler: logging.Handler) -> None:
    """Common logging setup for both regular and textual modes."""
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Setup root logger
    file_handlers = _add_file_handlers(log_dir, timestamp)
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[console_handler, file_handlers["privacypark"]],
    )

    # Silence verbose loggers
    for logger_name in ("requests", "urllib3"):
        logging.getLogger(logger_name).setLevel(logging.WARNING)


def setup_logging(log_dir: Path, *, textual: bool = False, verbose: int = 0) -> None:
    """Configure logging with file and console handlers."""
    # The log file always records DEBUG; --verbose only controls the console
    log_level = {0: logging.WARNING, 1: logging.INFO}.get(verbose, logging.DEBUG)
    if textual:
        console_handler = RichHandler(
            level=log_level,
            rich_tracebacks=False,
            markup=True,
            tracebacks_word_wrap=False,
            enable_link_path=False,
        )
        console_handler.setFormatter(logging.Formatter("%(message)s", datefmt="[%X]"))
    else:
        console_handler = RichHandler(level=log_level)

    _setup_logging_common(log_dir, console_handler)


async def run_workflow(
    cfg: WorkflowConfig,
    *,
    config_path: Path,
    no_rich_ui: bool = False,
    verbose: int = 0,
) -> None:
    """Run a PrivacyPark workflow defined in a YAML configuration file."""
    log_dir = Path(cfg.settings.log_dir).resolve() if cfg.settings.log_dir else (config_path.parent / "logs").resolve()

    # Fail early if we detect a mismatch between configuration and saved manifest
    check_workflow_manifest(cfg)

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
