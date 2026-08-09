"""SDV single-table synthesizers."""

from __future__ import annotations

from typing import Any

import pandas as pd

from privacypark.core.exceptions import ModelNotFoundError
from privacypark.generators.actors.base import AbstractActor, ModelProtocol
from privacypark.generators.columns import prefix_kind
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
        """Generate SDV metadata for a DataFrame, in the format expected by SDV."""
        from sdv.metadata import Metadata

        columns = {}
        for name, column in data.items():
            kind = prefix_kind(str(name))
            if kind is not None:
                sdtype = "categorical" if kind == "categorical" else "numerical"
            elif (
                isinstance(column.dtype, pd.CategoricalDtype)
                or pd.api.types.is_object_dtype(column)
                or pd.api.types.is_string_dtype(column)
            ):
                sdtype = "categorical"
            else:
                sdtype = "numerical"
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

    def _seed_sampling(self, model: ModelProtocol) -> None:
        """Ensure that sdv sampling draws its random numbers from our seeded PRNG,
        not from its hard-coded ``FIXED_RNG_SEED``.
        """
        if (seed := self.seed) is None:
            return
        # Public in some SDV versions, underscore-private in others.
        setter = getattr(model, "set_random_state", None) or getattr(model, "_set_random_state", None)
        if setter is None:
            self._log_warning(
                "This SDV version exposes no way to set the sampling random state, so repetitions "
                "of %s may all return the same rows.",
                self._model_name,
            )
            return
        setter(seed)

    def generate(
        self, model: ModelProtocol, count: int, *, output_file_path: str = "disable", **gen_params: Any
    ) -> pd.DataFrame:
        self._seed_sampling(model)
        return model.sample(count, output_file_path=output_file_path, **gen_params)
