import asyncio
from dataclasses import replace
import io
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import ray

from privacypark.datatypes import DomainConfig, Generator, WorkflowConfig
from privacypark.generators.preprocessing import inverse_transform_data, transform_data
from privacypark.generators.registry import GeneratorRegistry
from privacypark.modules.base.module import AbstractModule
from privacypark.utils.decorators import checkpoint


log = logging.getLogger(__name__)


async def spin_actor(generator_config: Generator) -> tuple[ray.actor.ActorHandle, str, str, bool]:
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
    sample_df: pd.DataFrame,
    domain: DomainConfig,
    generator_config: Generator,
    rep_number: int,
    synth_count: int,
    timeout_generation: int = 3600,  # 1 hour by default
) -> pd.DataFrame:
    # Transform the data into the format expected by the generator
    actor, nominal_encoder, continuous_encoder, np_version_mismatch = await spin_actor(generator_config)
    data, preprocessor = transform_data(sample_df, domain, nominal_encoder, continuous_encoder)

    try:
        # Generation and inverse transformation
        if np_version_mismatch:
            log.warning("Encountered numpy version mismatch. Using CSV serialization as a fallback.")
            # Serialize DataFrame to CSV in memory
            csv_buffer = io.StringIO()
            data.to_csv(csv_buffer, index=False)
            csv_str = csv_buffer.getvalue()

            # Add timeout to prevent hanging if actor becomes unresponsive
            encoded_data_str = await asyncio.wait_for(
                actor.fit_and_generate_csv_string.remote(csv_str, synth_count, _random_seed_offset=rep_number),
                timeout=timeout_generation,
            )
            encoded_data = pd.read_csv(io.StringIO(encoded_data_str))
        else:
            # Add timeout to prevent hanging if actor becomes unresponsive
            encoded_data = await asyncio.wait_for(
                actor.fit_and_generate.remote(data, synth_count, _random_seed_offset=rep_number),
                timeout=timeout_generation,
            )
    except asyncio.TimeoutError:
        log.exception("Timeout waiting for actor to complete generation. Terminating actor.")
        await actor.__ray_terminate__.remote()
        raise

    # Decode the generated data
    synth_df = inverse_transform_data(encoded_data, preprocessor)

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

    @checkpoint(
        relative_path="rep={rep_number}/model={generator_config.name}/{sample_df_path.stem}.synthetic.csv",
        no_reload=True,
    )
    async def run_each_rep(self, sample_df_path, domain_path, generator_config, rep_number):
        # Load domain configuration
        json_string = domain_path.read_text()
        domain = DomainConfig.from_json_string(json_string)

        return await generate_sample(
            pd.read_csv(sample_df_path), domain, generator_config, rep_number, self.synth_count
        )

    async def run_each(
        self,
        generator_config,
    ):
        futures = []
        for i in range(self.reps):
            rep_folder = self.output_path / f"rep={i}"

            all_sample_paths = sorted(rep_folder.glob("*.sample.csv"))
            all_domain_paths = sorted(rep_folder.glob("*.sample.json"))

            for sample_df_path, domain_path in zip(all_sample_paths, all_domain_paths, strict=True):
                f = self.run_each_rep(sample_df_path, domain_path, generator_config, i)
                futures.append(f)

        await self._collect_futures_with_progress(futures, generator_config.name)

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
