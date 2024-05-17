from .base import Provider
import synthcity.plugins


class SynthcityModelAdapter:
    def __init__(self, model):
        self._model = model

    def fit(self, orig_df, **kwargs):
        return self._model.fit(orig_df)

    def generate(self, count, **kwargs):
        loader = self._model.generate(count, **kwargs)
        return loader.dataframe()


@Provider.define
def synthcity_provider(model, **kwargs):
    m = synthcity.plugins.Plugins().get(model, **kwargs)
    return SynthcityModelAdapter(m)
