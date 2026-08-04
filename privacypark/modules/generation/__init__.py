import logging

from pathlib import Path

from privacypark import utils
from privacypark.datatypes import WorkflowConfig
from privacypark.generators.flow import GeneratorFlow
from privacypark.modules.base.module import AbstractModule
from privacypark.utils import derive_seed, load_df, make_rng
from privacypark.utils.decorators import checkpoint


log = logging.getLogger(__name__)


class MissingConfigError(ValueError):
    def __init__(self) -> None:
        super().__init__("Generation config is missing.")


class InsufficientRecordsError(ValueError):
    def __init__(self, dataset_path: Path, available_count: int, requested_count: int) -> None:
        msg = (
            f"Impossible to sample {requested_count} record(s) from file {dataset_path} "
            f"which has only {available_count} record(s)."
        )
        super().__init__(msg)


class DuplicateDatasetStemError(ValueError):
    def __init__(self, duplicates: list[str]) -> None:
        msg = f"Multiple dataset files share the same filename stem: {duplicates}. Rename the files to unique names."
        super().__init__(msg)


class DatasetDomainCountError(ValueError):
    def __init__(self, dataset_paths: list[Path], domain_paths: list[Path]) -> None:
        datasets = ", ".join(p.name for p in dataset_paths) or "(none)"
        domains = ", ".join(p.name for p in domain_paths) or "(none)"
        msg = (
            f"'dataset.filename' matched {len(dataset_paths)} file(s) but 'dataset.domain' matched "
            f"{len(domain_paths)}; each dataset needs exactly one domain (paired by sorted order).\n"
            f"  filenames: [{datasets}]\n"
            f"  domains:   [{domains}]"
        )
        super().__init__(msg)


class GenerationModule(AbstractModule):
    def __init__(self, cfg: WorkflowConfig, ui) -> None:
        super().__init__(__name__, cfg, ui)

        if cfg.modules.generation is None:
            raise MissingConfigError

        self.dataset_paths = cfg.dataset.filename
        self.domain_paths = cfg.dataset.domain
        if len(self.dataset_paths) != len(self.domain_paths):
            raise DatasetDomainCountError(self.dataset_paths, self.domain_paths)
        stems = [p.stem for p in self.dataset_paths]
        if duplicates := sorted({stem for stem in stems if stems.count(stem) > 1}):
            raise DuplicateDatasetStemError(duplicates)
        self.output_path = Path(cfg.modules.generation.output_path)
        self.sample_count = cfg.modules.generation.sample_count
        self.reps = cfg.modules.generation.reps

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
            if self.sample_count is None:
                sample_path.symlink_to(dataset_path.resolve())
            else:
                dataset = load_df(dataset_path)
                if self.sample_count > len(dataset):
                    raise InsufficientRecordsError(dataset_path, len(dataset), self.sample_count)
                rng = make_rng(derive_seed(repetition, dataset_path.stem))  # Local per-dataset RNG
                sample = dataset.sample(n=self.sample_count, replace=False, random_state=rng)
                sample.to_csv(sample_path, index=False)
            log.info("Created %s", sample_path)

            domain_copy_path = output_dir / (dataset_path.stem + ".sample.csv.json")
            domain_copy_path.unlink(missing_ok=True)
            domain_copy_path.symlink_to(domain_path.resolve())
            log.info("Created %s", domain_copy_path)

    async def run(self) -> None:
        # 1. Prepare the samples
        self.logger.info("Creating samples of the input dataset")
        futures = [self.create_samples(repetition=i) for i in range(self.reps)]
        await self._collect_futures_with_progress(futures, "preparation")

        # 2. Generate a synthetic dataset for each repetition, model, etc.
        self.logger.info("Generating synthetic data for module generation")
        await GeneratorFlow(self.name, self.cfg, self.ui).run()

        self.logger.info("Start the generation")


# Module entry point
async def run(cfg, ui):
    module = GenerationModule(cfg, ui)
    return await module.run()
