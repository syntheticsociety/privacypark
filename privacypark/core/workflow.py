"""Workflow execution engine for privacypark"""

import asyncio
import importlib
import logging

import ray

from privacypark import utils
from privacypark.datatypes import WorkflowConfig


# Configure logging
log = logging.getLogger(__name__)


async def run_modules(cfg: WorkflowConfig, ui=None):
    """Run workflow modules"""

    seed = cfg.settings.seed
    if seed:
        log.info("Using random seed: %s", seed)
        utils.random.RANDOM_SEED = seed
        utils.seed_random(seed)

    for modpath in cfg.settings.modules:
        log.info("Starting module %s", modpath)

        mod = importlib.import_module(f".{modpath}", package="privacypark")
        await ui.update_status(mod.__name__, "inprogress") if ui else None

        try:
            await mod.run(cfg, ui)
        except Exception:
            log.exception("Module %s failed", modpath)
            break

        log.info("Finished module %s", modpath)


async def run_workflow(cfg: WorkflowConfig, *, no_rich_ui=False, ray_dashboard=False, verbose=0):
    # Configure logging
    from rich.logging import RichHandler

    log_level = logging.INFO if verbose == 1 else logging.DEBUG if verbose >= 2 else logging.WARNING

    ray.init(
        ignore_reinit_error=True,
        log_to_driver=True,
        configure_logging=True,
        logging_level=log_level,
        include_dashboard=ray_dashboard,
        num_cpus = cfg.settings.num_cpus,
        num_gpus = cfg.settings.num_gpus,
    )

    if no_rich_ui:
        logging.basicConfig(level=log_level, format="%(message)s", datefmt="[%X]", handlers=[RichHandler()])
        ray_logger = logging.getLogger("ray")
        ray_logger.setLevel(log_level)
        for handler in ray_logger.handlers:
            ray_logger.removeHandler(handler)
        ray_logger.addHandler(RichHandler())

        ui = None
        await run_modules(cfg, ui)
        return

    # Initialize UI first if enabled to provide a user interface for monitoring the workflow progress
    from privacypark.ui.textual import TextualUI

    async def callback():
        await asyncio.sleep(0.5)
        await run_modules(cfg, ui)

    ui = TextualUI(callback)

    logging.basicConfig(
        level=log_level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=False, markup=True, tracebacks_word_wrap=False, enable_link_path=False)],
    )
    log_ray = logging.getLogger("ray")
    # Remove all handles and replace with RichHandler
    for handler in log_ray.handlers:
        log_ray.removeHandler(handler)
    log_ray.addHandler(
        RichHandler(rich_tracebacks=False, markup=True, tracebacks_word_wrap=False, enable_link_path=False)
    )
    log_ray.handlers[0].setFormatter(logging.Formatter("%(message)s", datefmt="[%X]"))

    # Disable debug logging for ray.dashboard:
    logging.getLogger("ray.dashboard").setLevel(logging.WARNING)
    logging.getLogger("requests").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)

    await ui.run_async()
