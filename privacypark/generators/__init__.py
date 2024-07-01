import asyncio
import logging
from pathlib import Path

from omegaconf import OmegaConf
from tqdm.asyncio import tqdm

from privacypark.generators.provider import GeneratorConfig, Provider


log = logging.getLogger(__name__)


def generator_config_from_omegaconf(generator_name, generator):
    generator = OmegaConf.to_container(generator, resolve=True)
    return GeneratorConfig(
        name=generator_name,
        model=generator["model"],
        model_params=generator.get("model_params", {}),
        fit_params=generator.get("fit_params", {}),
        gen_params=generator.get("gen_params", {}),
        runtime_env=generator.get("runtime_env", {}),
    )


class GeneratorFlow:
    def __init__(self, cfg):
        self.cfg = cfg

    async def run_each(
        self,
        module_name,
        generator_config,
        sample_df_path,
        synth_df_path
    ):
        # Module parameters
        synth_count = self.cfg.modules.get(module_name).synth_count
        reps = self.cfg.modules.get(module_name).reps

        actor = Provider.get_model_from_config(generator_config)

        futures = []
        for i in range(reps):
            # Format input/output path and ensure parent folder exists
            sample_df_rep_path = Path(str(sample_df_path).format(rep=i))
            synth_df_rep_path = Path(str(synth_df_path).format(rep=i))
            synth_df_rep_path.parent.mkdir(parents=True, exist_ok=True)
            
            checkpoint = Path(f"{synth_df_rep_path}.chk")
            if checkpoint.exists():
                continue

            f = asyncio.wrap_future(actor.fit_and_generate.remote(
                    sample_df_rep_path,
                    synth_count,
                    output_file_path=synth_df_rep_path,
                    _random_seed_offset=i,
                ).future())
            futures.append(f)

        tqdm_desc = f"privacypark.{module_name}: Generate synthetic dataset ({generator_config.name})"
        await tqdm.gather(*futures, desc=tqdm_desc)

    async def run(self, module_name):
        """
        Run synthetic data generation for the specified module, e.g.,
        privacy.attribute_inference or privacy.membership_inference.
        """
        output_path = Path(self.cfg.modules.get(module_name).output_path)
        sample_path = output_path / "rep={rep}/orig_df.csv"

        futures = [
            self.run_each(
                module_name,
                generator_config_from_omegaconf(generator_name, generator),
                sample_path,
                output_path / "rep={rep}" / f"model={generator_name}" / "synth_df.csv"
            )
            for generator_name, generator in self.cfg.generators.items()
        ]
        await asyncio.gather(*futures)
