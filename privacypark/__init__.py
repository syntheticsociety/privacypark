import importlib
import logging

from privacypark import utils


# Configure logging
log = logging.getLogger(__name__)


def initialize_environment(import_list, seed):
    for mod in import_list:
        importlib.import_module(mod, package=__package__)

    utils.RANDOM_SEED = seed
    utils.seed_random(seed)


def run_workflow(cfg):
    import_list = cfg.settings.get("imports", [])
    seed = cfg.settings.get("seed")
    if seed:
        log.info(f"Random seed: {seed}")

    initialize_environment(import_list, seed)

    for modpath in cfg.settings.modules:
        log.info(f"Starting module {modpath}")

        mod = importlib.import_module(f".{modpath}", package=__package__)
        mod.run(cfg)

        log.info(f"Finished module {modpath}")
