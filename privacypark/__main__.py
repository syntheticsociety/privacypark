import asyncio
import os
from pathlib import Path

import click
from omegaconf import OmegaConf
import ray

from . import run_workflow


@click.command()
@click.option("-c", "--config", type=click.Path(exists=True), required=True, help="Workflow configuration file")
def main(config):
    # Better tracebacks
    from rich.traceback import install
    install(show_locals=False, suppress=[click, ray, asyncio], width=120, extra_lines=0)

    config = Path(config)
    # Add custom resolver for config parent folder path
    OmegaConf.register_new_resolver("workdir", lambda: config.parent)

    cfg = OmegaConf.load(config)
    
    # Add custom resolver for pixi plugin
    os.environ['RAY_RUNTIME_ENV_PLUGINS'] = '[{"class": "privacypark.ray_plugins.pixi:PixiPlugin"}]'

    ray.init(ignore_reinit_error=True, log_to_driver=False)
    run_workflow(cfg)


if __name__ == "__main__":
    main()
