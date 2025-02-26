from abc import ABC, abstractmethod
import logging
from pathlib import Path
import warnings

import pandas as pd
import ray
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import KBinsDiscretizer

from privacypark.generators.privatepgm import AIMModel, MSTModel
from privacypark.utils import checkpoint, deterministic


class ModelNotFoundError(Exception):
    def __init__(self, model_name):
        super().__init__(f"Model not found: {model_name}")


class AbstractActor(ABC):
    """
    Extensible class for generating synthetic data using any model.
    """

    def __init__(self, model_name: str, model_params=None, fit_params=None, gen_params=None):
        self._model_name = model_name
        self._model_params = model_params or {}
        self._fit_params = fit_params or {}
        self._gen_params = gen_params or {}

    def _log_debug(self, *args, **kwargs):
        logger = logging.getLogger(__name__)
        logger.info(*args, **kwargs)

    @abstractmethod
    def _get_model_cls(self, model_name: str):
        pass

    def get_class_name(self):
        return self.__class__.__name__

    def get_model_instance(self, **kwargs):
        model_cls = self._get_model_cls(self._model_name)
        p = self._model_params.copy()
        p.update(kwargs)

        self._log_debug("[%s] Creating model instance %s with parameters %s",
                  self.get_class_name(), model_cls.__name__, p)
        return model_cls(**self._model_params)

    def fit_model(self, data: pd.DataFrame):
        self._log_debug("[%s] Fitting model with data shape %s and parameters %s",
                  self.get_class_name(), data.shape, self._fit_params)
        model = self.get_model_instance()
        model.fit(data, **self._fit_params)
        return model

    def generate_data(self, model, count: int):
        self._log_debug("[%s] Generating %d samples with parameters %s",
                  self.get_class_name(), count, self._gen_params)
        return model.sample(count, **self._gen_params)

    @deterministic
    @checkpoint(track="output_file_path")
    def fit_and_generate(
        self,
        data: Path | pd.DataFrame,
        count: int | None = None,
        output_file_path: (str | Path | None) = None,
        _random_seed_offset: int = 0,
    ) -> pd.DataFrame | None:
        if isinstance(data, Path):
            data = pd.read_csv(data)

        if count is None:
            count = data.shape[0]

        model = self.fit_model(data)
        synth_df = self.generate_data(model, count)

        if output_file_path:
            synth_df.to_csv(output_file_path, index=False)
        else:
            return synth_df


@ray.remote(num_cpus=1)
class BuiltinActor(AbstractActor):
    """A Ray actor for generating synthetic data using baseline models."""

    def _get_model_cls(self, model_name):
        from .builtin import HeadModel, IndHistModel, ResampleModel

        all_models = {
            "head": HeadModel,
            "resample": ResampleModel,
            "indhist": IndHistModel,
        }

        if model_name not in all_models:
            raise ModelNotFoundError(model_name)

        return all_models[model_name]


@ray.remote(num_cpus=1, num_gpus=.1)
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
        self._model_params["metadata"] = metadata

        # Convert bool columns to int
        for col in data.select_dtypes("bool"):
            data[col] = data[col].astype(int)
        # Convert category columns to object
        for col in data.select_dtypes("category"):
            data[col] = data[col].astype(object)

        return super().fit_model(data)


@ray.remote(num_cpus=1, num_gpus=.1)
class SynthCityActor(AbstractActor):
    def _get_model_cls(self, model_name: str):
        return NotImplemented

    def get_model_instance(self):
        from synthcity.plugins import Plugins
        return Plugins().get(self._model_name, **self._model_params)

    def generate_data(self, model, count: int):
        self._log_debug("[%s] Generating %d samples with parameters %s",
            self.get_class_name(), count, self._gen_params)
        return model.generate(count, **self._gen_params).dataframe()


@ray.remote(num_cpus=1)
class DPartActor(AbstractActor):
    def _get_model_cls(self, model_name: str):
        from dpart.engines import DPsynthpop, Independent, PrivBayes

        models = {
            "privbayes": PrivBayes,
            "independent": Independent,
            "dpsynthpop": DPsynthpop
        }

        if model_name not in models:
            raise ModelNotFoundError(model_name)
        return models[model_name]

    def get_bounds(self, data: pd.DataFrame):
        bounds = {}
        for col in data.columns:
            if col.startswith("minmax"):
                bounds[col] = {"min": 0, "max": 1}  # MinMaxScaler default range
            elif col.startswith("nominal_onehot"):
                bounds[col] = {"categories": [0, 1]}
            elif col.startswith(("nominal_as_ordinal", "ordinal")) or data[col].dtype == "object":
                bounds[col] = {"categories": data[col].unique().tolist()}
            elif data[col].dtype.name == "category" or col.startswith(("nominal_passthrough", "passthrough_extra")):
                bounds[col] = {"categories": data[col].cat.categories.tolist()}
            elif data[col].dtype.name == "bool":
                bounds[col] = {"categories": [False, True]}
            else:
                bounds[col] = {"min": data[col].min(), "max": data[col].max()}
        return bounds

    def fit_model(self, data: pd.DataFrame):
        model = self.get_model_instance(bounds=self.get_bounds(data))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(data)
        return model

    def generate_data(self, model, count: int):
        if not isinstance(count, int):
            msg = f"'count' must be an integer, but got {count!r} (type: {type(count).__name__})."
            raise TypeError(msg)

        return model.sample(count)


@ray.remote(num_cpus=1, num_gpus=.1)
class RAPActor(AbstractActor):
    """A Ray actor for generating synthetic data using RAP."""

    def _get_model_cls(self, model_name: str):
        from .rap import RAPModel, RAPSoftmaxModel

        all_models = {
            "rap": RAPModel,
            "rapsoftmax": RAPSoftmaxModel
        }

        if model_name not in all_models:
            raise ModelNotFoundError(model_name)

        return all_models[model_name]

    def generate_data(self, model, count: int):
        self._log_debug("[%s] Generating %d samples with parameters %s",
            self.get_class_name(), count, self._gen_params)
        return model.generate(count, **self._gen_params)


@ray.remote(num_cpus=1, num_gpus=.1)
class CTABGANActor(AbstractActor):
    def _get_model_cls(self, model_name: str):
        from privacypark.generators.ctab_gan_plus_dp import CTABGANSynthesizer

        if model_name != "ctabganplusdp":
            raise ModelNotFoundError(model_name)

        return CTABGANSynthesizer

    def fit_model(self, data: pd.DataFrame):
        model = self.get_model_instance()
        model.fit(data, categorical=list(range(data.shape[1])))
        return (model, data.columns)

    def generate_data(self, model_columns, count: int):
        model, columns = model_columns
        arr = model.sample(count)
        return pd.DataFrame(arr, columns=columns)


@ray.remote(num_cpus=1, num_gpus=.1)
class PrivatePGMActor(AbstractActor):
    def _get_model_cls(self, model_name: str):


        models = {
            "aim": AIMModel,
            "mst": MSTModel
        }

        if model_name not in models:
            raise ModelNotFoundError(model_name)
        return models[model_name]

    def fit_model(self, data: pd.DataFrame):
        data = data.copy()

        n_bins = self._model_params.get("n_bins", 32)
        cols_to_discretize = [col for col in data.select_dtypes("number").columns if data[col].nunique() > n_bins]

        encoder = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="uniform")
        transformer = ColumnTransformer([("discretizer", encoder, cols_to_discretize)], remainder="passthrough")
        transformer.set_output(transform="pandas")
        data_transformed = transformer.fit_transform(data)

        model = super().fit_model(data_transformed)
        model.column_transformer = transformer
        return model

    def generate_data(self, model, count: int):
        df_transformed = model.sample(count, **self._gen_params)

        # If the model has a column transformer, use it to inverse transform the discretized columns.
        if hasattr(model, "column_transformer"):
            return model.column_transformer.inverse_transform(df_transformed)
        return df_transformed
