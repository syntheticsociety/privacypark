import asyncio
import importlib
import logging

import ray

from privacypark import utils


# Configure logging
log = logging.getLogger(__name__)


def initialize_environment(import_list, seed):
    for mod in import_list:
        importlib.import_module(mod, package=__package__)

    if seed:
        log.info("Using random seed: %s", seed)
        utils.RANDOM_SEED = seed
        utils.seed_random(seed)


async def run_modules(cfg, ui=None):
    """Run workflow modules"""

    for modpath in cfg.settings.modules:
        log.info("Starting module %s", modpath)

        mod = importlib.import_module(f".{modpath}", package=__package__)
        modname = mod.__name__
        await ui.update_progress(modname, status="inprogress") if ui else None

        try:
            await mod.run(cfg, ui)
            await ui.update_progress(modname, status="complete") if ui else None
        except Exception as e:
            # how do we define modname without running the module?
            await ui.update_progress(modname, status="failed") if ui else None
            log.exception("Module %s failed: %s", modpath, e)
            break

        log.info("Finished module %s", modpath)


async def run_workflow(cfg, *, use_rich_ui=False, ray_dashboard=False, verbose=0):
    # Configure logging
    # from rich.logging import RichHandler

    log_level = logging.INFO if verbose == 1 else logging.DEBUG if verbose >= 2 else logging.WARNING
    ray.init(
        ignore_reinit_error=True,
        log_to_driver=True,
        configure_logging=True,
        logging_level=log_level,
        include_dashboard=ray_dashboard,
    )

    if not use_rich_ui:
        raise NotImplementedError("Rich UI is required for now")

    # Initialize UI first if enabled to provide a user interface for monitoring the workflow progress
    from privacypark.interface import TextualUI

    async def callback():
        # Initialize environment
        log.warning("Initializing environment")
        await asyncio.sleep(5)
        import_list = cfg.settings.get("imports", [])
        seed = cfg.settings.get("seed")
        initialize_environment(import_list, seed)

        # Run modules
        from rich.logging import RichHandler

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
        log_ray.addHandler(RichHandler(rich_tracebacks=False, markup=True, tracebacks_word_wrap=False, enable_link_path=False))
        log_ray.handlers[0].setFormatter(logging.Formatter("%(message)s", datefmt="[%X]"))

        await run_modules(cfg, ui)

    ui = TextualUI(callback)
    t1 = asyncio.create_task(ui.run_async())
    await t1

