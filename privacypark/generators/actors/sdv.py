"""SDV single-table synthesizers."""

from __future__ import annotations

from typing import Any, ClassVar

import pandas as pd

from privacypark.generators.actors.base import AbstractActor, ModelProtocol
from privacypark.generators.registry import register_provider


@register_provider(
    "sdv",
    pixi_env="env-sdv",
    nominal_encoder="passthrough",
    continuous_encoder="minmax",
    num_gpus=lambda model: 0.01 if model == "GaussianCopulaSynthesizer" else 0.1,
)
class SDVActor(AbstractActor[ModelProtocol]):
    """Run SDV single-table synthesizers."""

    GEN_PARAMS: ClassVar[dict[str, Any]] = {"output_file_path": "disable"}

    def _get_model_cls(self, model_name: str) -> type[ModelProtocol]:
        import sdv.single_table

        return getattr(sdv.single_table, model_name)

    def generate_metadata(self, data: pd.DataFrame) -> Any:
        from sdv.metadata import Metadata

        columns = {}
        for name, column in data.items():
            if (
                isinstance(column.dtype, pd.CategoricalDtype)
                or pd.api.types.is_object_dtype(column)
                or pd.api.types.is_string_dtype(column)
            ):
                sdtype = "categorical"
            elif pd.api.types.is_bool_dtype(column):
                sdtype = "boolean"
            elif pd.api.types.is_numeric_dtype(column):
                sdtype = "numerical"
            else:
                raise TypeError(f"Unsupported column type: {column.dtype} for column {name}")
            columns[name] = {"sdtype": sdtype}
        return Metadata.load_from_dict({"columns": columns})

    def fit_model(self, data: pd.DataFrame) -> ModelProtocol:
        data = data.infer_objects()

        for col in data.select_dtypes("bool"):
            data[col] = data[col].astype(int)  # type: ignore[assignment]
        for col in data.select_dtypes("category"):
            data[col] = data[col].astype(object)  # type: ignore[assignment]

        metadata = self.generate_metadata(data)
        metadata._updated = False  # noqa: SLF001
        self._model_params["metadata"] = metadata
        self._log_debug("Setting metadata for SDV model: %s", metadata)

        return super().fit_model(data)
