"""Configuration management for privacypark."""

from pathlib import Path

import cattrs
from omegaconf import OmegaConf

from privacypark.datatypes import WorkflowConfig


def load_config(config_path: str | Path) -> WorkflowConfig:
    """Load a workflow configuration from a YAML file.

    Args:
        config_path: Path to the configuration file

    Returns:
        WorkflowConfig: The loaded configuration
    """
    config_path = Path(config_path)

    # Register workdir resolver for relative paths
    OmegaConf.register_new_resolver("workdir", lambda: config_path.parent)

    # Load and resolve the configuration
    dict_config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)

    # Convert to a structured object
    return cattrs.structure(dict_config, WorkflowConfig)
