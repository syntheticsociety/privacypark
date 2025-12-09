"""Command-line interface for privacypark."""

import asyncio
import os

from pathlib import Path

import cattrs
import click
import ray

from omegaconf import OmegaConf

from privacypark.core.workflow import run_workflow
from privacypark.datatypes import WorkflowConfig


@click.command()
@click.option(
    "-c",
    "--config",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="Workflow configuration file",
)
@click.option(
    "-v",
    "--verbose",
    count=True,
    help="Increase verbosity: -v for INFO, -vv for DEBUG. Default: WARNING",
)
@click.option("-d", "--dashboard", is_flag=True, help="Start Ray dashboard")
@click.option(
    "-nr",
    "--no-rich-ui",
    is_flag=True,
    help="Disable interactive UI",
)
@click.option("-nt", "--no-tqdm", is_flag=True, help="Disable TQDM progress bar")
def main(
    *,
    config: Path,
    verbose: int,
    dashboard: bool,
    no_rich_ui: bool,
    no_tqdm: bool,
) -> None:
    """Run a PrivacyPark workflow defined in a YAML configuration file."""
    # Add custom resolver for config parent folder path
    OmegaConf.register_new_resolver("workdir", lambda: config.parent)

    # Load workflow configuration
    dictionary_config = OmegaConf.to_container(OmegaConf.load(config), resolve=True)
    cfg = cattrs.structure(dictionary_config, WorkflowConfig)

    # Add custom resolver for pixi plugin
    os.environ["RAY_RUNTIME_ENV_PLUGINS"] = '[{"class": "privacypark.ray_plugins.pixi:PixiPlugin"}]'

    # Limit memory usage by jax:
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

    # Limit excessive logging from tqdm
    os.environ["TQDM_MININTERVAL"] = "5"
    os.environ["TQDM_DELAY"] = "2"
    os.environ["TQDM_DYNAMIC_NCOLS"] = "1"
    if no_tqdm:
        # Disable TQDM progress bar
        os.environ["TQDM_DISABLE"] = "1"

    try:
        asyncio.run(
            run_workflow(
                cfg,
                config_path=config,
                no_rich_ui=no_rich_ui,
                ray_dashboard=dashboard,
                verbose=verbose,
            )
        )
    finally:
        if ray.is_initialized():
            ray.shutdown()


if __name__ == "__main__":
    main()
