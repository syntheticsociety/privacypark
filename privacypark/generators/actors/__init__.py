"""Generator actors.

Each profider file ``<provider>.py`` defines a single actor class, with metadata
for configuration and required pixi environment.
"""

from .base import AbstractActor, ModelProtocol


__all__ = ["AbstractActor", "ModelProtocol"]
