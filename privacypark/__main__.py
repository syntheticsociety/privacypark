import logging
import os
from pathlib import Path

import click
from omegaconf import OmegaConf
import ray

from . import run_workflow


@click.command()
@click.option("-c", "--config", type=click.Path(exists=True), required=True, help="Workflow configuration file")
@click.option("-v", "--verbose", count=True, help="Increase verbosity: -v for info, -vv for debug")
@click.option("-d", "--dashboard", is_flag=True, help="Start Ray dashboard")
def main(config, verbose, dashboard):
    config = Path(config)
    # Add custom resolver for config parent folder path
    OmegaConf.register_new_resolver("workdir", lambda: config.parent)
    cfg = OmegaConf.load(config)

    # Add custom resolver for pixi plugin
    os.environ["RAY_RUNTIME_ENV_PLUGINS"] = '[{"class": "privacypark.ray_plugins.pixi:PixiPlugin"}]'

    level = logging.INFO if verbose == 1 else logging.DEBUG if verbose >= 2 else logging.WARNING
    logging.basicConfig(level=level)

    ray.init(
        ignore_reinit_error=True,
        log_to_driver=True,
        configure_logging=True,
        logging_level=level,
        include_dashboard=dashboard,
    )
    run_workflow(cfg)


if __name__ == "__main__":
    main()
