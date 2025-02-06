import json
import logging
from pathlib import Path

import joblib
import pandas as pd
import ray

from privacypark.generators.preprocessing import (
    inverse_transform_data,
    transform_data,
)
from privacypark.generators.provider import GeneratorConfig, Provider
from privacypark.utils import checkpoint


log = logging.getLogger(__name__)


def generator_config_from_omegaconf(generator_name, generator):
    from omegaconf import OmegaConf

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

        domain_path = Path(self.cfg.dataset.domain)
        if not domain_path.exists():
            raise FileNotFoundError(f"Domain file not found: {domain_path}")
        with domain_path.open() as f:
            self.domain = json.load(f)

    async def run_each(
        self,
        module_name,
        generator_config,
        sample_df_path,
        synth_df_path
    ):
        from tqdm.asyncio import tqdm

        # Module parameters
        synth_count = self.cfg.modules.get(module_name).synth_count
        reps = self.cfg.modules.get(module_name).reps

        futures = []
        for i in range(reps):
            # Format input/output path and ensure parent folder exists
            sample_df_rep_path = Path(str(sample_df_path).format(rep=i))
            synth_df_rep_path = Path(str(synth_df_path).format(rep=i))
            synth_df_rep_path.parent.mkdir(parents=True, exist_ok=True)

            checkpoint_encoded = synth_df_rep_path.with_suffix(".encoded.chk")
            if checkpoint_encoded.exists():
                continue

            actor = Provider.get_model_from_config(generator_config)

            # Preprocessing
            logging.info(f"Preprocessing {sample_df_rep_path}")
            sample_df_rep = pd.read_csv(sample_df_rep_path)
            data, preprocessor = transform_data(sample_df_rep, self.domain)
            preprocessor_path = synth_df_rep_path.with_suffix(".preprocessor.pkl")
            joblib.dump(preprocessor, preprocessor_path, compress=1)

            # Generation
            logging.info(f"Generating synthetic data ({generator_config.name})")
            f = actor.fit_and_generate.remote(
                    ray.put(data),
                    synth_count,
                    output_file_path=synth_df_rep_path.with_suffix(".encoded.csv"),
                    _random_seed_offset=i,
                )
            futures.append(f)

        if len(futures) != 0:
            tqdm_desc = f"privacypark.{module_name}: Generate synthetic dataset ({generator_config.name})"
            await tqdm.gather(*futures, desc=tqdm_desc)

        # Postprocessing
        for i in range(reps):
            synth_df_rep_path = Path(str(synth_df_path).format(rep=i))
            await self.postprocess_synthetic_data(synth_df_rep_path=synth_df_rep_path)

    @checkpoint(track="synth_df_rep_path")
    async def postprocess_synthetic_data(self, synth_df_rep_path):
        """Post-process the generated synthetic data."""
        preprocessor_path = synth_df_rep_path.with_suffix(".preprocessor.pkl")
        preprocessor = joblib.load(preprocessor_path)

        synth_df_rep = pd.read_csv(synth_df_rep_path.with_suffix(".encoded.csv"))
        synth_df_rep = inverse_transform_data(synth_df_rep, preprocessor)
        synth_df_rep.to_csv(synth_df_rep_path, index=False)

    async def run(self, module_name):
        """
        Run synthetic data generation for the specified module, e.g.,
        privacy.attribute_inference or privacy.membership_inference.
        """
        output_path = Path(self.cfg.modules.get(module_name).output_path)
        sample_path = output_path / "rep={rep}/orig_df.csv"

        for generator_name, generator in self.cfg.generators.items():
            await self.run_each(
                module_name,
                generator_config_from_omegaconf(generator_name, generator),
                sample_path,
                output_path / "rep={rep}" / f"model={generator_name}" / "synth_df.csv"
            )
