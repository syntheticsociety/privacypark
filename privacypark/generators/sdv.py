import sdv.tabular

from .base import Provider


class SDVModelAdaptor:
    def __init__(self, model):
        self._model = model

    def fit(self, orig_df, **kwargs):
        return self._model.fit(orig_df, **kwargs)

    def generate(self, count, **kwargs):
        return self._model.sample(count, **kwargs)


@Provider.define
def sdv_provider(model, **kwargs):
    try:
        m = getattr(sdv.tabular, model)
        return SDVModelAdaptor(m(**kwargs))
    except AttributeError as exc:
        raise KeyError(f"Model not found: {model}") from exc
