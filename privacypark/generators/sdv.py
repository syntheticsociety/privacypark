import pandas as pd
import ray


@ray.remote(runtime_env={"sdv": ">=1.13.1,<1.14"})
class SDVActor:
    """A Ray actor for generating synthetic data using SDV (version 1.13)."""

    def __init__(self, model_name, model_params=None, fit_params=None, gen_params=None):
        import sdv.single_table

        self._model_cls = getattr(sdv.single_table, model_name)
        self._model_params = model_params or {}
        self._fit_params = fit_params or {}
        self._gen_params = gen_params or {}

    def fit_and_generate(self, orig_df: pd.DataFrame, count: int):
        from sdv.metadata import SingleTableMetadata

        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(orig_df)
        metadata._updated = False  # disable warning to save metadata to disk

        model = self._model_cls(metadata=metadata, **self._model_params)
        model.fit(orig_df, **self._fit_params)
        return None, model.sample(count, output_file_path="disable", **self._gen_params)
