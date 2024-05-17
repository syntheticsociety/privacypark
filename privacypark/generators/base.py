import pandas


class Provider:
    _providers = {}

    @classmethod
    def define(cls, fn=None, name=None):
        def decorator(fn):
            p = name or fn.__name__.removesuffix("_provider")
            if p in cls._providers:
                raise KeyError(f"Provider already defined: {p}")
            return cls.redefine(fn, name)

        if fn is None:
            return decorator
        return decorator(fn)

    @classmethod
    def redefine(cls, fn=None, name=None):
        def decorator(fn):
            p = name or fn.__name__.removesuffix("_provider")
            cls._providers[p] = fn
            return fn

        if fn is None:
            return decorator
        return decorator(fn)

    @classmethod
    def get_model(cls, name, **kwargs):
        if ":" not in name:
            # Default to the builtin provider
            return cls.get_model(f"builtin:{name}", **kwargs)
        provider, model = name.split(":", 1)
        if provider in cls._providers:
            return cls._providers[provider](model, **kwargs)
        raise KeyError(f"Provider not defined: {provider}")


_BUILTIN_MODELS = {}


@Provider.define
def builtin_provider(model, **kwargs):
    if model in _BUILTIN_MODELS:
        return _BUILTIN_MODELS[model](**kwargs)
    raise KeyError(f"Model not found: {model}")


def _builtin_model(klass=None, name=None):
    def decorator(klass):
        global _BUILTIN_MODELS
        m = name or klass.__name__.removeprefix("Builtin").lower()
        _BUILTIN_MODELS[m] = klass
        return klass

    if klass is None:
        return decorator
    return decorator(klass)


@_builtin_model
class BuiltinResample:
    def fit(self, df):
        self._df = df

    def generate(self, count, replace=False):
        return self._df.sample(count, replace=replace)


@_builtin_model
class BuiltinHead:
    def fit(self, df):
        self._df = df

    def generate(self, count):
        if count > len(self._df):
            max_msg = f"({len(self._df)} rows max)"
            raise ValueError(f"Cannot generate {count} rows {max_msg}")
        return self._df.head(count)


@_builtin_model(name="IndHist")
class BuiltinIndHist:
    def fit(self, df):
        self._df = df

    def generate(self, count):
        return pandas.DataFrame(
            {
                attr: self._df[attr].sample(
                    count,
                    replace=True,
                    ignore_index=True)
                for attr in self._df.columns
            },
            columns=self._df.columns)
