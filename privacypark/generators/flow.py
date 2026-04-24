import asyncio
import io
import logging

from pathlib import Path

import numpy as np
import pandas as pd

from attrs import evolve

from privacypark.datatypes import DomainConfig, Generator, WorkflowConfig
from privacypark.generators.preprocessing import get_bounds_from_preprocessor, inverse_transform_data, transform_data
from privacypark.generators.registry import GeneratorRegistry
from privacypark.modules.base.module import AbstractModule
from privacypark.utils.decorators import checkpoint


log = logging.getLogger(__name__)


# TODO: This should go when the preprocessing is unified
def determine_encoder_types(classname):
    # Determine encoder types based on actor class
    encoder_config = {
        ("SDVActor", "SynthCityActor"): ("passthrough", "minmax"),
        ("DPartActor",): ("OneHotEncoder", "minmax"),
        ("PrivatePGMActor", "RAPActor"): ("OrdinalEncoder", "kbin"),
    }
    for classes, (nominal, continuous) in encoder_config.items():
        if classname in classes:
            nominal_encoder = nominal
            continuous_encoder = continuous
            break
    else:
        nominal_encoder = "OrdinalEncoder"
        continuous_encoder = "minmax"

    log.debug("Using encoders: nominal=%s, continuous=%s for %s", nominal_encoder, continuous_encoder, classname)

    return nominal_encoder, continuous_encoder


class SingleRunGenerator:
    def __init__(
        self,
        sample_df_path: Path,
        domain_path: Path,
        generator_config: Generator,
        rep: int,
        synth_count: int,
        output_path: Path,
    ) -> None:
        self.sample_df_path = sample_df_path
        self.domain_path = domain_path
        self.generator_config = generator_config
        self.rep = rep
        self.synth_count = synth_count
        self.output_path = output_path
        self.output_path.mkdir(parents=True, exist_ok=True)

        # Actor info attributes
        self.classname = GeneratorRegistry.get_class_name_from_config(self.generator_config)
        self.nominal_encoder = None
        self.continuous_encoder = None

    @checkpoint(relative_path="{self.sample_df_path.stem}.encoded.csv", no_reload=False)
    async def generate_encoded_data(self, data: pd.DataFrame, preprocessor) -> pd.DataFrame:
        """Generate encoded synthetic data."""
        actor = GeneratorRegistry.get_model_from_config(self.generator_config)

        # TODO: remove
        # Set bounds for DPartActor if needed
        if self.classname == "DPartActor":
            bounds = get_bounds_from_preprocessor(data, preprocessor)
            log.info("Setting bounds for DPartActor: %s", bounds)
            await actor.set_bounds.remote(bounds)

        # TODO: always use csv
        np_version_mismatch = np.__version__ != await actor.get_numpy_version.remote()
        if np_version_mismatch:
            log.info("Numpy version mismatch. Using CSV serialization fallback.")
            csv_buffer = io.StringIO()
            data.to_csv(csv_buffer, index=False)
            encoded_data_str = await actor.fit_and_generate_csv_string.remote(
                csv_buffer.getvalue(), self.synth_count, _random_seed_offset=self.rep
            )
            return pd.read_csv(io.StringIO(encoded_data_str))

        return await actor.fit_and_generate.remote(data, self.synth_count, _random_seed_offset=self.rep)

    @checkpoint(relative_path="{self.sample_df_path.stem}.synthetic.csv", no_reload=True)
    async def run(self) -> pd.DataFrame:
        """Run complete synthetic data generation pipeline."""
        # Load configuration and data
        domain = DomainConfig.from_json_string(self.domain_path.read_text())
        sample_df = pd.read_csv(self.sample_df_path)

        # Initialize actor and transform data
        nominal_encoder, continuous_encoder = determine_encoder_types(self.classname)
        data, preprocessor = transform_data(sample_df, domain, nominal_encoder, continuous_encoder)

        # Generate and transform synthetic data
        encoded_data = await self.generate_encoded_data(data, preprocessor)
        synth_df = inverse_transform_data(encoded_data, preprocessor)

        # Preserve original data types
        for col in synth_df.columns:
            synth_df[col] = synth_df[col].astype(sample_df.dtypes[col], errors="ignore")
        return synth_df


# TODO: This should not be a Module anymore. Reading cfg is unnecessary, and it doesn't need ui access. The parameters should be passed and that's it
class GeneratorFlow(AbstractModule):
    def __init__(self, module_name: str, cfg: WorkflowConfig, ui) -> None:
        super().__init__(module_name, cfg, ui)

        module_name_short = module_name.rsplit(".", maxsplit=1)[-1]
        module = getattr(cfg.modules, module_name_short)

        self.reps = module.reps
        self.synth_count = module.synth_count
        self.output_path = Path(module.output_path)

    async def run_each(
        self,
        generator_config: Generator,
    ) -> None:
        futures = []
        for rep in range(self.reps):
            rep_folder = self.output_path / f"rep={rep}"

            all_sample_paths = sorted(rep_folder.glob("*.sample.csv"))
            all_domain_paths = sorted(rep_folder.glob("*.sample.json"))

            for sample_df_path, domain_path in zip(all_sample_paths, all_domain_paths, strict=True):
                single_run = SingleRunGenerator(
                    sample_df_path,
                    domain_path,
                    generator_config,
                    rep,
                    self.synth_count,
                    rep_folder / f"model={generator_config.name}",
                )
                futures.append(single_run.run())

        await self._collect_futures_with_progress(futures, generator_config.name)

    async def run(self) -> None:
        """
        Run synthetic data generation for the specified module, e.g.,
        privacy.attribute_inference or privacy.membership_inference.
        """
        # Run all generators in parallel
        tasks = [
            self.run_each(evolve(generator, name=generator_name))
            for generator_name, generator in self.cfg.generators.items()
        ]
        await asyncio.gather(*tasks)
