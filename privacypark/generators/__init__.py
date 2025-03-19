import asyncio
import logging
from pathlib import Path

import joblib
import pandas as pd
import ray
from tqdm.asyncio import tqdm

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
    def __init__(self, cfg, module_name, ui):
        self.cfg = cfg
        self.module_name = module_name
        self.ui = ui

        module_name_short = module_name.split(".")[-1]

        self.reps = cfg.modules.get(module_name_short).reps
        self.synth_count = cfg.modules.get(module_name_short).synth_count
        self.output_path = Path(cfg.modules.get(module_name_short).output_path)

    @checkpoint(track="synth_df_path")
    async def _generate_sample(
            self,
            sample_df_path,
            synth_df_path,
            domain_path,
            generator_config,
            preprocessor_path,
            rep_number
        ):
            # Load domain configuration
            from privacypark.datatypes.domain_config import DomainConfig
            json_string = domain_path.read_text()
            domain = DomainConfig.model_validate_json(json_string)

            # Spin up the actor
            actor = Provider.get_model_from_config(generator_config)
            actor_classname = await actor.get_class_name.remote()
            nominal_encoder = (
                "passthrough" if actor_classname in ("SDVActor", "SynthCityActor") else
                "OneHotEncoder" if actor_classname == "DPartActor" else
                "OrdinalEncoder"
            )
            log.debug("Using nominal encoder %s for actor %s", nominal_encoder, actor_classname)
            # add an ordinal encoder to kbin discretizer for privatepgm and rap
            continuous_encoder = (
                "kbin" if actor_classname in ("PrivatePGMActor", "RAPActor") else
                "minmax"
            )
            log.debug("Using continuous encoder %s for actor %s", continuous_encoder, actor_classname)

            # Preprocessing
            from privacypark.generators.preprocessing import inverse_transform_data, transform_data
            log.info("Preprocessing %s", sample_df_path)
            sample_df_rep = pd.read_csv(sample_df_path)
            dtypes = sample_df_rep.dtypes
            data, preprocessor = transform_data(sample_df_rep, domain, nominal_encoder, continuous_encoder)
            joblib.dump(preprocessor, preprocessor_path, compress=1)

            # Generation
            log.info("Generating synthetic data (%s)", generator_config.name)
            synth_df_encoded_path = synth_df_path.with_suffix(".encoded.csv")
            await actor.fit_and_generate.remote(
                ray.put(data),
                self.synth_count,
                output_file_path=synth_df_encoded_path,
                _random_seed_offset=rep_number,
            )

            encoded_data = pd.read_csv(synth_df_encoded_path)
            synth_df = inverse_transform_data(encoded_data, preprocessor)
            # Try to fix dtypes
            for col in synth_df.columns:
                synth_df[col] = synth_df[col].astype(dtypes[col], errors="ignore")
            synth_df.to_csv(synth_df_path, index=False)

    async def run_each(
        self,
        generator_name,
        generator_config,
    ):

        futures = []
        for i in range(self.reps):
            rep_folder = self.output_path / f"rep={i}"
            rep_model_folder = rep_folder / f"model={generator_name}"
            rep_model_folder.mkdir(parents=True, exist_ok=True)

            all_sample_paths = sorted(rep_folder.glob("*.sample.csv"))
            all_domain_paths = sorted(rep_folder.glob("*.sample.json"))

            for (sample_df_path, domain_path) in zip(all_sample_paths, all_domain_paths, strict=True):
                synth_df_path = rep_model_folder / (sample_df_path.name.replace(".sample.csv", ".synthetic.csv"))
                preprocessor_path = synth_df_path.with_suffix(".preprocessor.pkl")
                f = self._generate_sample(
                    sample_df_path,
                    synth_df_path,
                    domain_path,
                    generator_config,
                    preprocessor_path,
                    i,
                )
                futures.append(f)

        if self.ui:
            await self.ui.update_progress(self.module_name, task=generator_config.name, progress=0, total=len(futures))
            for i, fut in enumerate(asyncio.as_completed(futures)):
                await fut
                await self.ui.update_progress(self.module_name, task=generator_config.name, progress=i + 1, total=len(futures))
        else:
            tqdm_desc = f"privacypark.{self.module_name}: Generate synthetic dataset ({generator_config.name})"
            await tqdm.gather(*futures, desc=tqdm_desc)

    async def run(self):
        """
        Run synthetic data generation for the specified module, e.g.,
        privacy.attribute_inference or privacy.membership_inference.
        """
        # Run all generators in parallel
        tasks = [
            self.run_each(
            generator_name,
            generator_config_from_omegaconf(generator_name, generator),
            )
            for generator_name, generator in self.cfg.generators.items()
        ]
        await asyncio.gather(*tasks)
