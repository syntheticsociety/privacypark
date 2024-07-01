import ray

from .actor import AbstractActor


@ray.remote(num_cpus=1)
class SynthCityActor(AbstractActor):
    def _get_model_cls(self, model_name: str):
        return NotImplemented
    
    def get_model_instance(self):
        from synthcity.plugins import Plugins
        return Plugins().get(self._model_name, **self._model_params)

    def generate_data(self, model, count: int):
        print("SynthCityActor:", model, count)
        return model.generate(count, **self._gen_params).dataframe()
