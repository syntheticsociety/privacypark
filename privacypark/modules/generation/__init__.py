import json
import logging

from pathlib import Path

import pandas as pd

from privacypark.core.exceptions import PrivacyParkError
from privacypark.datatypes import DomainConfig, FeatureType, WorkflowConfig
from privacypark.generators.flow import GeneratorFlow, domain_summary_path
from privacypark.generators.preprocessing import domain_summary
from privacypark.modules.base.module import AbstractModule
from privacypark.modules.generation.validation import (
    check_columns,
    read_header,
    validate_sample,
    warn_high_cardinality,
    warn_missing_values,
)
from privacypark.utils import derive_seed, make_rng
from privacypark.utils.decorators import checkpoint


__all__ = [
    "GenerationModule",
    "run",
]

log = logging.getLogger(__name__)


class InsufficientRecordsError(PrivacyParkError, ValueError):
    """Raised when a dataset has fewer rows than the configured sample_count."""

    def __init__(self, dataset_path: Path, available_count: int, requested_count: int) -> None:
        msg = (
            f"Impossible to sample {requested_count} record(s) from file {dataset_path} "
            f"which has only {available_count} record(s)."
        )
        super().__init__(msg)


class GenerationModule(AbstractModule):
    def __init__(self, cfg: WorkflowConfig, ui) -> None:
        super().__init__(__name__, cfg, ui)

        self.dataset_paths = cfg.dataset.filename
        self.domain_paths = cfg.dataset.domain
        self.output_path = Path(cfg.modules.generation.output_path)
        self.sample_count = cfg.modules.generation.sample_count
        self.reps = cfg.modules.generation.reps
        self.models = sorted({generator.model for generator in cfg.generators.values()})

    @checkpoint(relative_path="rep={repetition}/.symlinks.chk")
    async def create_samples(self, repetition: int) -> None:
        output_dir = self.output_path / f"rep={repetition}"
        output_dir.mkdir(parents=True, exist_ok=True)

        # Remove stale links before retrying a partially completed step.
        for dataset_path, domain_path in zip(self.dataset_paths, self.domain_paths, strict=True):
            sample_path = output_dir / (dataset_path.stem + ".sample.csv")
            sample_path.unlink(missing_ok=True)
            domain = DomainConfig.from_json_string(domain_path.read_text())
            # Validate the full dataset because its ranges and categories are used to fit the encoders.
            # round_trip preserves numeric precision when reading CSV files.
            # Read labels as text so "01" keeps its leading zero and "1" stays "1" even with missing values.
            labels = [column for column, feature in domain.features.items() if feature != FeatureType.continuous]
            dataset = pd.read_csv(
                dataset_path,
                float_precision="round_trip",
                dtype=dict.fromkeys(labels, str),
                keep_default_na=False,
                na_values=[""],
            )
            validate_sample(dataset, dataset_path, domain)
            domain.validate_bounds(dataset)

            if self.sample_count is None:
                sample = dataset
                sample_path.symlink_to(dataset_path.resolve())
            else:
                if self.sample_count > len(dataset):
                    raise InsufficientRecordsError(dataset_path, len(dataset), self.sample_count)
                rng = make_rng(derive_seed(repetition, dataset_path.stem))
                sample = dataset.sample(n=self.sample_count, replace=False, random_state=rng)
                validate_sample(sample, dataset_path, domain, allow_empty_columns=True)
                sample.to_csv(sample_path, index=False)
            log.info("Created %s", sample_path)

            if repetition == 0:
                # All repetitions and generators share the full dataset's ranges and categories
                summary_path = domain_summary_path(self.output_path, dataset_path.stem)
                summary_path.write_text(json.dumps(domain_summary(dataset, domain), indent=2), encoding="utf-8")
                log.info("Created %s", summary_path)
                # Warn once per run
                warn_missing_values(sample, dataset_path, self.models)
                warn_high_cardinality(sample, dataset_path, domain)

            domain_copy_path = output_dir / (dataset_path.stem + ".sample.csv.json")
            domain_copy_path.unlink(missing_ok=True)
            domain_copy_path.symlink_to(domain_path.resolve())
            log.info("Created %s", domain_copy_path)

    def _check_generators(self) -> None:
        if not self.cfg.generators:
            msg = (
                "No generators are configured, so this run would prepare the samples and produce "
                "no synthetic data. Add at least one entry under 'generators', for example "
                "'hist: {model: builtin:indhist}'."
            )
            raise PrivacyParkError(msg)

    def _check_datasets(self) -> None:
        """Check and reject datasets that have only one single column, or duplicate column names."""
        for dataset_path in self.dataset_paths:
            check_columns(read_header(dataset_path), dataset_path)

    async def run(self) -> None:
        self._check_datasets()
        self._check_generators()

        # 1. Prepare the samples
        self.logger.info("Creating samples of the input dataset")
        futures = [self.create_samples(repetition=i) for i in range(self.reps)]
        await self._collect_futures_with_progress(futures, "preparation")

        # 2. Generate a synthetic dataset for each repetition, model, etc.
        self.logger.info(
            "Generating synthetic data: %d generator(s) over %d repetition(s)", len(self.cfg.generators), self.reps
        )
        await GeneratorFlow(self.name, self.cfg, self.ui).run()

        self.logger.info("Wrote synthetic data to %s", self.output_path)


# Module entry point
async def run(cfg, ui):
    module = GenerationModule(cfg, ui)
    return await module.run()
