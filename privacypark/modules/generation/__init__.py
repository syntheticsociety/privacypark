import logging

from pathlib import Path
from typing import TYPE_CHECKING

from privacypark.generators import GeneratorFlow
from privacypark.modules.base.module import AbstractModule
from privacypark.utils import load_df
from privacypark.utils.decorators import checkpoint, deterministic


if TYPE_CHECKING:
    from privacypark.datatypes import WorkflowConfig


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


class GenerationModule(AbstractModule):
    def __init__(self, cfg: "WorkflowConfig", ui) -> None:
        super().__init__(__name__, cfg, ui)

        if cfg.modules.generation is None:
            raise MissingConfigError

        self.dataset_paths = cfg.dataset.filename
        self.domain_paths = cfg.dataset.domain
        self.output_path = Path(cfg.modules.generation.output_path)
        self.sample_count = cfg.modules.generation.sample_count
        self.reps = cfg.modules.generation.reps

    def _create_directories(self) -> None:
        self.output_path.mkdir(parents=True, exist_ok=True)

    @checkpoint(relative_path="rep={repetition}/.symlinks.chk")
    @deterministic
    async def create_samples(self, repetition: int) -> None:
        output_dir = self.output_path / f"rep={repetition}"
        output_dir.mkdir(parents=True, exist_ok=True)

        for dataset_path in self.dataset_paths:
            sample_path = output_dir / (dataset_path.stem + ".sample.csv")
            if self.sample_count is None:
                if sample_path.exists():
                    sample_path.unlink()
                dataset_path.symlink_to(sample_path.resolve())
            else:
                dataset = load_df(dataset_path)
                if self.sample_count > len(dataset):
                    raise InsufficientRecordsError(dataset_path, len(dataset), self.sample_count)
                sample = dataset.sample(n=self.sample_count, replace=False)
                sample.to_csv(sample_path, index=False)
            log.info("Created %s", sample_path)

        for domain_path in self.domain_paths:
            domain_copy_path = output_dir / (domain_path.stem + ".sample.csv.json")
            domain_copy_path.symlink_to(domain_path.resolve())
            log.info("Created %s", domain_copy_path)

    async def run(self) -> None:
        # 1. Prepare the samples
        self.logger.info("Creating samples of the input dataset")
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
