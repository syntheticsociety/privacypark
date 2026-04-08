import logging

from pathlib import Path
from typing import TYPE_CHECKING

from privacypark.modules.base.module import AbstractModule
from privacypark.utils import load_df
from privacypark.utils.decorators import checkpoint, deterministic


if TYPE_CHECKING:
    from privacypark.datatypes import WorkflowConfig


log = logging.getLogger(__name__)


# TODO: I do not know if this is a Error that should be checked here
class MissingConfigError(ValueError):
    def __init__(self) -> None:
        super().__init__("Generation config is missing.")


class MissingDomainError(ValueError):
    def __init__(self) -> None:
        super().__init__("Domain file is missing in the dataset configuration.")


class FilePatternNotFoundError(FileNotFoundError):
    def __init__(self, filename: str) -> None:
        super().__init__(f"No files matching {filename} found.")


class SymlinkSampleConflictError(ValueError):
    def __init__(self) -> None:
        super().__init__("Cannot create a symlink and sample the dataset at the same time.")


class InsufficientRecordsError(ValueError):
    def __init__(self, dataset_path: Path, available_count: int, requested_count: int) -> None:
        msg = (
            f"Impossible to sample {requested_count} record(s) from file {dataset_path} "
            f"which has only {available_count} record(s)."
        )
        super().__init__(msg)


class GenerationModule(AbstractModule):
    def __init__(self, cfg: WorkflowConfig, ui) -> None:
        super().__init__(__name__, cfg, ui)

        # TODO: the config parameters that are passed to a module should not be needed to be revalidated. Errors like MissingConfigError do not make sense here. Instead a seperate validator should be implemented.
        if cfg.modules.generation is None:
            raise MissingConfigError
        if cfg.dataset.domain is None:
            raise MissingDomainError

        # Glob expansion for dataset and domain
        self.dataset_paths = sorted(Path(cfg.dataset.filename).parent.glob(Path(cfg.dataset.filename).name))
        self.domain_paths = sorted(Path(cfg.dataset.domain).parent.glob(Path(cfg.dataset.domain).name))

        if len(self.dataset_paths) == 0:
            raise FilePatternNotFoundError(cfg.dataset.filename)
        if len(self.domain_paths) == 0:
            raise FilePatternNotFoundError(cfg.dataset.domain)
        # We now set right variables that the module needs
        self.output_path = Path(cfg.modules.generation.output_path)

        self.use_symlinks = cfg.modules.generation.use_symlinks
        self.sample_count = cfg.modules.generation.sample_count
        self.reps = cfg.modules.generation.reps

        if self.use_symlinks and self.sample_count is not None:
            raise SymlinkSampleConflictError

    def _create_directories(self) -> None:
        self.output_path.mkdir(parents=True, exist_ok=True)

    @checkpoint(relative_path="rep={repetition}/.symlinks.chk")
    @deterministic
    async def create_samples(self, repetition: int) -> None:
        output_dir = self.output_path / f"rep={repetition}"
        output_dir.mkdir(parents=True, exist_ok=True)

        for dataset_path in self.dataset_paths:
            sample_path = output_dir / (dataset_path.stem + ".sample.csv")
            if self.use_symlinks:
                if sample_path.exists():
                    sample_path.unlink()
                dataset_path.symlink_to(sample_path.resolve())
            else:
                dataset = load_df(dataset_path)
                sample_count = self.sample_count or 0  # TODO: fixme with better configuration validation
                if sample_count > len(dataset):
                    raise InsufficientRecordsError(dataset_path, len(dataset), self.sample_count)
                sample = dataset.sample(n=self.sample_count, replace=False)
                sample.to_csv(sample_path, index=False)
            log.info("Created %s", sample_path)

    async def run(self) -> None:
        # 1. Prepare the samples
        self.logger.info("Creating samples of the input dataset")  # This should be simplified
        futures = [self.create_samples(repetition=i, _random_seed_offset=i) for i in range(self.reps)]
        await self._collect_futures_with_progress(futures, "preparation")

        # 2. Generate a synthetic dataset for each repetition, model, etc.
        self.logger.info("Generating synthetic data for module generation")
        await GeneratorFlow(self.name, self.cfg, self.ui).run()

        self.logger.info("Start the generation")


# Module entry point
async def run(cfg, ui):
    module = GenerationModule(cfg, ui)
    return await module.run()


# TODO: The double run definitions here is pointless. Instead there should be reuseable steps:
# 1. Prepare the samples
# 2. Run the generation
# Maybe reuse some module tools like the collect futures with progress
