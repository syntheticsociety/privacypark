from pathlib import Path

import click
import ray

from omegaconf import OmegaConf

from . import run_workflow


@click.command()
@click.option("-c", "--config", type=click.Path(exists=True), required=True, help="Workflow configuration file")
def main(config):
    config = Path(config)
    # Add custom resolver for config parent folder path
    OmegaConf.register_new_resolver("workdir", lambda: config.parent)

    cfg = OmegaConf.load(config)
    
    ray.init(ignore_reinit_error=True, num_cpus=8, log_to_driver=False)
    run_workflow(cfg)


if __name__ == "__main__":
    main()
