import ray


@ray.remote(num_cpus=1)
class SynthCityActor:
    def __init__(self, model_name, model_params=None, fit_params=None, gen_params=None):
        from synthcity.plugins import Plugins

        self._model = Plugins().get(model_name, **(model_params or {}))
        self._fit_params = fit_params or {}
        self._gen_params = gen_params or {}

    def fit_and_generate(self, orig_df, count):
        self._model.fit(orig_df, **self._fit_params)
        return None, self._model.generate(count, **self._gen_params).dataframe()
