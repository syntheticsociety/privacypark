import logging

from pathlib import Path

import pandas as pd

from privacypark.core.exceptions import PrivacyParkError
from privacypark.datatypes import DomainConfig, WorkflowConfig
from privacypark.generators.flow import GeneratorFlow
from privacypark.modules.base.module import AbstractModule
from privacypark.modules.generation.validation import (
    DuplicateColumnError,
    InvalidSampleError,
    SingleColumnDatasetError,
    check_columns,
    read_header,
    validate_sample,
    warn_high_cardinality,
    warn_missing_values,
)
from privacypark.utils import derive_seed, make_rng
from privacypark.utils.decorators import checkpoint


__all__ = [
    "DuplicateColumnError",
    "GenerationModule",
    "InsufficientRecordsError",
    "InvalidSampleError",
    "SingleColumnDatasetError",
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

        # Pair each dataset with its domain and key both files by the dataset stem so the
        # association is carried in the filenames ("foo.sample.csv" <-> "foo.sample.csv.json").
        # unlink(missing_ok=True) keeps the step idempotent if a previous run failed partway.
        for dataset_path, domain_path in zip(self.dataset_paths, self.domain_paths, strict=True):
            sample_path = output_dir / (dataset_path.stem + ".sample.csv")
            sample_path.unlink(missing_ok=True)
            domain = DomainConfig.from_json_string(domain_path.read_text())

            # Either symlink the original dataset (if we don't subsample) or create a sample of the dataset
            if self.sample_count is None:
                sample = pd.read_csv(dataset_path)
                validate_sample(sample, dataset_path, domain)
                sample_path.symlink_to(dataset_path.resolve())
            else:
                dataset = pd.read_csv(dataset_path)
                if self.sample_count > len(dataset):
                    raise InsufficientRecordsError(dataset_path, len(dataset), self.sample_count)
                rng = make_rng(derive_seed(repetition, dataset_path.stem))  # Local per-dataset RNG
                sample = dataset.sample(n=self.sample_count, replace=False, random_state=rng)
                validate_sample(sample, dataset_path, domain)
                sample.to_csv(sample_path, index=False)
            log.info("Created %s", sample_path)

            if repetition == 0:  # Warn once per run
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
