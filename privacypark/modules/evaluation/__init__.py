import asyncio
import logging
from pathlib import Path

from tqdm.asyncio import tqdm

from privacypark.generators import GeneratorFlow
from privacypark.utils import checkpoint, deterministic, load_df


log = logging.getLogger(__name__)


def make_sample_path(output_dir, original_df_path):
    return output_dir / (original_df_path.stem + ".sample.csv")


def create_symlink(origin_path, destination_path):
    log.info("Creating symlink from %s to %s", origin_path, destination_path)
    if destination_path.exists():
        destination_path.unlink()
    destination_path.symlink_to(origin_path.resolve())


class EvaluationFlow:
    def __init__(self, cfg, ui):
        self.cfg = cfg
        self.ui = ui

        self.output_path = Path(cfg.modules.evaluation.output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)

        # Glob expansion for dataset and domain
        self.original_df_paths = sorted(
            Path(cfg.dataset.filename).parent.glob(Path(cfg.dataset.filename).name)
        )
        self.original_domain_paths = sorted(
            Path(cfg.dataset.domain).parent.glob(Path(cfg.dataset.domain).name)
        )

        if len(self.original_df_paths) == 0:
            raise FileNotFoundError(f"Dataset file {cfg.dataset.filename} not found.")
        if len(self.original_domain_paths) == 0:
            raise FileNotFoundError(f"Domain file {cfg.dataset.domain} not found.")

        self.symlink_original = cfg.modules.evaluation.symlink_orig
        self.original_count = cfg.modules.evaluation.orig_count
        self.reps = cfg.modules.evaluation.reps

        if self.symlink_original and self.original_count is not None:
            msg = "Cannot create a symlink and sample the dataset at the same time."
            raise ValueError(msg)

    @deterministic
    async def prepare_original(self, *, output_dir: Path):
        for df_path in self.original_df_paths:
            sample_file = make_sample_path(output_dir, df_path)
            await self.prepare_single(df_path, sample_file)

        for domain_path in self.original_domain_paths:
            domain_target = make_sample_path(output_dir, domain_path)
            create_symlink(domain_path, domain_target.with_suffix(".json"))

    @checkpoint(track="sample_file")
    async def prepare_single(self, df_path, sample_file):
        if self.symlink_original or self.original_count is None:
            create_symlink(df_path, sample_file)
        else:
            original_df = load_df(df_path)
            if self.original_count > len(original_df):
                msg = (f"Impossible to sample {self.original_count} record(s) from file {df_path} "
                           f"which has only {len(original_df)} record(s).")
                raise ValueError(msg)
            sample_df = original_df.sample(n=self.original_count, replace=False)
            log.info("Saving sampled DataFrame from %s to %s", df_path, sample_file)
            sample_df.to_csv(sample_file, index=False)

    async def prepare_loop(self):
        async def _prep(i):
            output_dir_rep = self.output_path / f"rep={i}"
            output_dir_rep.mkdir(parents=True, exist_ok=True)
            await self.prepare_original(output_dir=output_dir_rep, _random_seed_offset=i)

        await self.ui.update_progress(__name__, task="preparation", progress=0, total=self.reps)
        for i, fut in enumerate(asyncio.as_completed([_prep(i) for i in range(self.reps)])):
            await fut
            if self.ui:
                await self.ui.update_progress(__name__, task="preparation", progress=i + 1, total=self.reps)

    async def run(self):
        # Prepare the original dataset
        await self.prepare_loop()

        # Generate a synthetic dataset for each repetition, model, etc.
        log.info("Generating synthetic data for module '%s'", "evaluation")
        await GeneratorFlow(self.cfg, __name__, self.ui).run()


async def run(cfg, ui):
    await EvaluationFlow(cfg, ui).run()
