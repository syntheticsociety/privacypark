import os
import ctypes
import logging
import importlib
import multiprocessing
import concurrent.futures
import hydra
import omegaconf


# NOTE: The value WORKDIR will be setup by initialize_environment()
omegaconf.OmegaConf.register_new_resolver("workdir", lambda: WORKDIR.value)


def initialize_environment(import_list, seed, mp_workdir):
    for mod in import_list:
        importlib.import_module(mod, package=__package__)

    global WORKDIR
    WORKDIR = mp_workdir

    from . import utils

    utils.RANDOM_SEED = seed
    utils.seed_random(seed)


def workdir(modpath):
    cfg = hydra.core.hydra_config.HydraConfig.get()
    output_dir = cfg.runtime.output_dir
    return f"{output_dir}/{modpath.replace('.', '/')}"


def run_workflow(cfg):
    log = logging.getLogger(__name__)
    import_list = cfg.settings.get("imports", [])
    seed = cfg.settings.get("seed")
    if seed:
        log.info(f"Random seed: {seed}")

    with multiprocessing.Manager() as manager:
        mp_workdir = manager.Value(ctypes.c_wchar_p, "", lock=False)
        initialize_environment(import_list, seed, mp_workdir)
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=cfg.settings.nprocs,
            initializer=initialize_environment,
            initargs=(import_list, seed, mp_workdir),
        ) as executor:
            for modpath in cfg.settings.modules:
                modcfg = cfg
                for part in modpath.split("."):
                    modcfg = modcfg and modcfg.get(part)

                if not modcfg:
                    log.warn(f"Skipping unconfigured module {modpath}")
                    continue

                log.info(f"Starting module {modpath}")

                modworkdir = workdir(modpath)
                os.makedirs(modworkdir, exist_ok=True)
                WORKDIR.value = modworkdir

                mod = importlib.import_module(f".{modpath}", package=__package__)
                mod.run(modworkdir, executor, modcfg, cfg)

                log.info(f"Finished module {modpath}")
