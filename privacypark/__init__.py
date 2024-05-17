import os
import importlib
import logging
import concurrent.futures
import hydra
import omegaconf


MODULES = ["privacy.attribute_inference"]
CURRENT_MODULE = None


def workdir(modpath=None):
    if modpath is None:
        modpath = CURRENT_MODULE or ""
    output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    return f"{output_dir}/{modpath.replace('.', '/')}"


omegaconf.OmegaConf.register_new_resolver("workdir", workdir)


log = logging.getLogger(__name__)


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
    with concurrent.futures.ProcessPoolExecutor(
            max_workers=cfg.settings.nprocs,
            initializer=initialize_environment,
            initargs=(import_list, seed)) as executor:
        for modpath in MODULES:
            modcfg = cfg
            for part in modpath.split("."):
                modcfg = modcfg and modcfg.get(part)
            if modcfg:
                log.info(f"Starting module {modpath}")
                global CURRENT_MODULE
                CURRENT_MODULE = modpath
                os.makedirs(workdir(), exist_ok=True)
                mod = importlib.import_module(
                    f".{modpath}", package=__package__)
                mod.run(workdir(), executor, modcfg, cfg)
                log.info(f"Finished module {modpath}")
