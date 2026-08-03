"""Private-PGM models."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from privacypark.generators.actors.base import AbstractActor, ModelProtocol
from privacypark.generators.registry import register_provider


@register_provider(
    "privatepgm",
    pixi_env="env-privatepgm",
    env_vars={"JAX_PLATFORMS": "gpu"},
    nominal_encoder="OrdinalEncoder",
    continuous_encoder="kbin",
    num_gpus=0.1,
    gpu_optional=False,
)
class PrivatePGMActor(AbstractActor[ModelProtocol]):
    """Run Private-PGM models."""

    @classmethod
    def _load_models(cls) -> Mapping[str, type[Any]]:
        from privacypark.vendors.privatepgm import AIMModel, MSTModel

        return {"aim": AIMModel, "mst": MSTModel}
