"""SDV single-table synthesizers."""

from __future__ import annotations

from typing import Any

import pandas as pd

from privacypark.core.exceptions import ModelNotFoundError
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

    def _get_model_cls(self, model_name: str) -> type[ModelProtocol]:
        import sdv.single_table

        try:
            return getattr(sdv.single_table, model_name)
        except AttributeError as exc:
            raise ModelNotFoundError(model_name) from exc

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

    def prepare_data(self, data: pd.DataFrame) -> pd.DataFrame:
        data = data.infer_objects()
        for col in data.select_dtypes("bool"):
            data[col] = data[col].astype(int)  # type: ignore[assignment]
        for col in data.select_dtypes("category"):
            data[col] = data[col].astype(object)  # type: ignore[assignment]
        return data

    def build_model(self, data: pd.DataFrame, **model_params: Any) -> ModelProtocol:
        metadata = self.generate_metadata(data)
        metadata._updated = False  # noqa: SLF001
        self._log_debug("Setting metadata for SDV model: %s", metadata)
        return super().build_model(data, metadata=metadata, **model_params)

    def generate(
        self, model: ModelProtocol, count: int, *, output_file_path: str = "disable", **gen_params: Any
    ) -> pd.DataFrame:
        return model.sample(count, output_file_path=output_file_path, **gen_params)
