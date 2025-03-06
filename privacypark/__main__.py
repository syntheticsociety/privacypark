import asyncio
import os
from pathlib import Path

import click
from omegaconf import OmegaConf

from . import run_workflow


@click.command()
@click.option("-c", "--config", type=click.Path(exists=True), required=True, help="Workflow configuration file")
@click.option("-v", "--verbose", count=True, help="Increase verbosity: -v for info, -vv for debug")
@click.option("-d", "--dashboard", is_flag=True, help="Start Ray dashboard")
@click.option("-nr", "--no-rich-ui", is_flag=True, help="Disable Rich interactive UI with progress tracking")
def main(config, verbose, dashboard, no_rich_ui):
    config = Path(config)
    # Add custom resolver for config parent folder path
    OmegaConf.register_new_resolver("workdir", lambda: config.parent)
    cfg = OmegaConf.load(config)

    # Add custom resolver for pixi plugin
    os.environ["RAY_RUNTIME_ENV_PLUGINS"] = '[{"class": "privacypark.ray_plugins.pixi:PixiPlugin"}]'

    asyncio.run(run_workflow(cfg, use_rich_ui=not no_rich_ui, ray_dashboard=dashboard, verbose=verbose))


if __name__ == "__main__":
    main()
