"""Built-in baseline models."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from privacypark.generators.actors.base import AbstractActor, ModelProtocol
from privacypark.generators.registry import register_provider


@register_provider("builtin", nominal_encoder="passthrough", continuous_encoder="passthrough")
class BuiltinActor(AbstractActor[ModelProtocol]):
    """Run built-in baseline models."""

    @classmethod
    def _load_models(cls) -> Mapping[str, type[Any]]:
        from privacypark.generators.builtin.models import HeadModel, IndHistModel, ResampleModel

        return {"head": HeadModel, "resample": ResampleModel, "indhist": IndHistModel}
