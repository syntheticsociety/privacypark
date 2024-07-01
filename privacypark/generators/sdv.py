import pandas as pd
import ray

from .actor import AbstractActor


@ray.remote(num_cpus=1)
class SDVActor(AbstractActor):
    """A Ray actor for generating synthetic data using SDV (version 1.13)."""

    def __init__(self, model_name, model_params=None, fit_params=None, gen_params=None):        
        super().__init__(model_name, model_params, fit_params, gen_params)
        self._gen_params["output_file_path"] = "disable"

    def _get_model_cls(self, model_name):
        import sdv.single_table
        
        return getattr(sdv.single_table, model_name)

    def fit_model(self, data: pd.DataFrame):
        from sdv.metadata import SingleTableMetadata

        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(data)
        metadata._updated = False  # disable warning to save metadata to disk
        self._model_params['metadata'] = metadata

        return super().fit_model(data)
