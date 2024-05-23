import importlib
import logging
import os

import hydra

from omegaconf import OmegaConf


def workdir():
    output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    return f"{output_dir}"

OmegaConf.register_new_resolver("workdir", workdir)

log = logging.getLogger(__name__)

MODULES = ["privacy.attribute_inference"]


def initialize_environment(import_list, seed):
    for mod in import_list:
        importlib.import_module(mod, package=__package__)
    if seed:
        import random
        random.seed(seed)
        import numpy.random
        numpy.random.seed(seed)
        import torch.random
        torch.random.manual_seed(seed)


def run_workflow(cfg):
    import_list = cfg.settings.get("imports", [])
    seed = cfg.settings.get("seed")
    if seed:
        log.info(f"Random seed: {seed}")

    initialize_environment(import_list, seed)
    os.makedirs(workdir(), exist_ok=True)

    for modpath in MODULES:
        log.info(f"Starting module {modpath}")   
        mod = importlib.import_module(
            f".{modpath}", package=__package__)
        mod.run(cfg)
        log.info(f"Finished module {modpath}")
