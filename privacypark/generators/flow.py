import asyncio
from dataclasses import replace
import io
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import ray
from tqdm.asyncio import tqdm

from privacypark.datatypes import DomainConfig, WorkflowConfig
from privacypark.generators.preprocessing import inverse_transform_data, transform_data
from privacypark.generators.registry import GeneratorRegistry
from privacypark.modules.base.module import AbstractModule
from privacypark.utils import checkpoint


log = logging.getLogger(__name__)


async def spin_actor(generator_config):
    # Spin up the actor
    actor: ray.actor.ActorHandle = GeneratorRegistry.get_model_from_config(generator_config)
    actor_classname = await actor.get_class_name.remote()
    nominal_encoder = (
        "passthrough"
        if actor_classname in ("SDVActor", "SynthCityActor")
        else "OneHotEncoder"
        if actor_classname == "DPartActor"
        else "OrdinalEncoder"
    )
    log.debug("Using nominal encoder %s for actor %s", nominal_encoder, actor_classname)
    # add an ordinal encoder to kbin discretizer for privatepgm and rap
    continuous_encoder = "kbin" if actor_classname in ("PrivatePGMActor", "RAPActor") else "minmax"
    log.debug("Using continuous encoder %s for actor %s", continuous_encoder, actor_classname)

    np_version_mismatch = np.__version__ != await actor.get_numpy_version.remote()

    return actor, nominal_encoder, continuous_encoder, np_version_mismatch


async def generate_sample(
    sample_df,
    domain,
    generator_config,
    rep_number,
    synth_count,
):
    # Transform the data into the format expected by the generator
    actor, nominal_encoder, continuous_encoder, np_version_mismatch = await spin_actor(generator_config)
    data, preprocessor = transform_data(sample_df, domain, nominal_encoder, continuous_encoder)

    # Generation and inverse transformation
    if np_version_mismatch:
        log.warning("Encountered numpy version mismatch. Using CSV serialization as a fallback.")
        # Serialize DataFrame to CSV in memory
        csv_buffer = io.StringIO()
        data.to_csv(csv_buffer, index=False)
        csv_str = csv_buffer.getvalue()

        encoded_data_str = await actor.fit_and_generate_csv_string.remote(
            csv_str, synth_count, _random_seed_offset=rep_number
        )
        encoded_data = pd.read_csv(io.StringIO(encoded_data_str))
    else:
        encoded_data = await actor.fit_and_generate.remote(data, synth_count, _random_seed_offset=rep_number)

    # Decode the generated data
    synth_df = inverse_transform_data(encoded_data, preprocessor)
    actor.__ray_terminate__.remote()

    for col in synth_df.columns:
        synth_df[col] = synth_df[col].astype(sample_df.dtypes[col], errors="ignore")
    return synth_df


class GeneratorFlow(AbstractModule):
    def __init__(self, module_name: str, cfg: WorkflowConfig, ui):
        super().__init__(module_name, cfg, ui)

        module_name_short = module_name.split(".")[-1]
        module = getattr(cfg.modules, module_name_short)

        self.reps = module.reps
        self.synth_count = module.synth_count
        self.output_path = Path(module.output_path)

    @checkpoint(track="synth_df_path")
    async def _generate_sample(self, sample_df_path, synth_df_path, domain_path, generator_config, rep_number):
        sample_df_rep = pd.read_csv(sample_df_path)

        # Load domain configuration
        json_string = domain_path.read_text()
        domain = DomainConfig.from_json_string(json_string)

        synth_df = await generate_sample(sample_df_rep, domain, generator_config, rep_number, self.synth_count)
        synth_df.to_csv(synth_df_path, index=False)

    async def run_each(
        self,
        generator_config,
    ):
        futures = []
        for i in range(self.reps):
            rep_folder = self.output_path / f"rep={i}"
            rep_model_folder = rep_folder / f"model={generator_config.name}"
            rep_model_folder.mkdir(parents=True, exist_ok=True)

            all_sample_paths = sorted(rep_folder.glob("*.sample.csv"))
            all_domain_paths = sorted(rep_folder.glob("*.sample.json"))

            for sample_df_path, domain_path in zip(all_sample_paths, all_domain_paths, strict=True):
                synth_df_path = rep_model_folder / (sample_df_path.name.replace(".sample.csv", ".synthetic.csv"))
                f = self._generate_sample(
                    sample_df_path,
                    synth_df_path,
                    domain_path,
                    generator_config,
                    i,
                )
                futures.append(f)

        if self.ui:
            await self.ui.update_task(self.module_name, generator_config.name, 0, len(futures))
            for i, fut in enumerate(asyncio.as_completed(futures)):
                await fut
                await self.ui.update_task(self.module_name, generator_config.name, i + 1, len(futures))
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
            self.run_each(replace(generator, name=generator_name))
            for generator_name, generator in self.cfg.generators.items()
        ]
        await asyncio.gather(*tasks)
