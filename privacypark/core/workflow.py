"""Workflow execution engine for privacypark."""

import asyncio
import importlib
import logging
import typing

from datetime import datetime
from pathlib import Path

import ray

from rich.logging import RichHandler

from privacypark import utils
from privacypark.datatypes import WorkflowConfig


if typing.TYPE_CHECKING:
    from privacypark.ui.textual import TextualUI


# Configure logging
log = logging.getLogger(__name__)


async def run_modules(cfg: WorkflowConfig, ui: "TextualUI|None" = None) -> None:
    """Run workflow modules."""
    seed = cfg.settings.seed
    if seed:
        log.info("Using random seed: %s", seed)
        utils.random.RANDOM_SEED = seed
        utils.seed_random(seed)

    for modpath in cfg.settings.modules:
        log.info("Starting module %s", modpath)

        mod = importlib.import_module(f".{modpath}", package="privacypark")
        if ui:
            await ui.update_status(mod.__name__, "inprogress")

        try:
            await mod.run(cfg, ui)
        except Exception:
            log.exception("Module %s failed", modpath)
            break

        log.info("Finished module %s", modpath)


def _add_file_handlers(log_dir: Path, timestamp: str) -> dict[str, logging.Handler]:
    """Create file handlers for privacypark and ray loggers."""
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    handlers = {}
    for name in ("privacypark", "ray"):
        handler = logging.FileHandler(log_dir / f"{name}_{timestamp}.log")
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(formatter)
        handlers[name] = handler

    return handlers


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

    # Setup Ray logger
    ray_logger = logging.getLogger("ray")
    ray_logger.setLevel(logging.DEBUG)
    ray_logger.handlers.clear()
    ray_logger.addHandler(console_handler)
    ray_logger.addHandler(file_handlers["ray"])

    # Silence verbose loggers
    for logger_name in ("ray.dashboard", "requests", "urllib3"):
        logging.getLogger(logger_name).setLevel(logging.WARNING)


def setup_logging(log_dir: Path, *, textual: bool = False, textual_verbose: int = 0) -> None:
    """Configure logging with file and console handlers."""
    if textual:
        log_level = {0: logging.WARNING, 1: logging.INFO}.get(textual_verbose, logging.DEBUG)
        console_handler = RichHandler(
            level=log_level,
            rich_tracebacks=False,
            markup=True,
            tracebacks_word_wrap=False,
            enable_link_path=False,
        )
        console_handler.setFormatter(logging.Formatter("%(message)s", datefmt="[%X]"))
    else:
        console_handler = RichHandler()

    _setup_logging_common(log_dir, console_handler)


async def run_workflow(
    cfg: WorkflowConfig,
    *,
    config_path: Path,
    no_rich_ui: bool = False,
    ray_dashboard: bool = False,
    verbose: int = 0,
) -> None:
    """Run a PrivacyPark workflow defined in a YAML configuration file."""
    log_dir = Path(cfg.settings.log_dir).resolve() if cfg.settings.log_dir else (config_path.parent / "logs").resolve()

    ray.init(
        ignore_reinit_error=True,
        log_to_driver=True,
        configure_logging=True,
        logging_level=logging.DEBUG,
        include_dashboard=ray_dashboard,
        num_cpus=cfg.settings.num_cpus,
        num_gpus=cfg.settings.num_gpus,
    )

    if no_rich_ui:
        setup_logging(log_dir)
        await run_modules(cfg, ui=None)
        return

    # Initialize UI first if enabled to provide a user interface for monitoring the workflow progress
    from privacypark.ui.textual import TextualUI

    async def callback() -> None:
        await asyncio.sleep(0.5)
        await run_modules(cfg, ui)

    ui = TextualUI(callback)
    setup_logging(log_dir, textual=True, textual_verbose=verbose)
    await ui.run_async()
