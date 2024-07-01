import asyncio
import logging
from pathlib import Path

from tqdm.asyncio import tqdm

from privacypark.generators import GeneratorFlow
from privacypark.utils import checkpoint, deterministic, load_df


log = logging.getLogger(__name__)
    

class EvaluationFlow:
    def __init__(self, cfg):
        self.cfg = cfg

        self.output_path = Path(cfg.modules.evaluation.output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)

        self.original_df = Path(cfg.dataset.filename)
        self.symlink_original = cfg.modules.evaluation.symlink_orig
        self.original_count = cfg.modules.evaluation.orig_count
        self.reps = cfg.modules.evaluation.reps

        if self.symlink_original and self.original_count is not None:
            raise ValueError("Cannot create a symlink and sample the dataset at the same time.")
        
        self.loop = asyncio.get_event_loop()

    @checkpoint(track="sample_df_path")
    @deterministic
    async def prepare_original(
        self,
        sample_df_path: Path,
    ):
        if self.symlink_original or self.original_count is None:
            log.info(f"Creating symlink from {self.original_df} to {sample_df_path}")
            sample_df_path.symlink_to(self.original_df.resolve())

        else:
            df = load_df(self.original_df)
            if self.original_count > len(df):
                raise ValueError(f"Impossible to sample {self.original_count}) records from an original dataset of {len(df)} record(s).")
            
            original_df = df.sample(n=self.original_count, replace=False)
            original_df.to_csv(sample_df_path, index=False)
    
    async def prepare_loop(self):
        async def _prep(i):
            output_dir_rep = self.output_path / f"rep={i}"
            output_dir_rep.mkdir(parents=True, exist_ok=True)
            await self.prepare_original(output_dir_rep / "orig_df.csv", _random_seed_offset=i)

        tqdm_desc = "evaluation: Prepare dataset for experiments"
        await tqdm.gather(*[_prep(i) for i in range(self.reps)], desc=tqdm_desc)


    def run(self):
        # Prepare the original dataset
        self.loop.run_until_complete(self.prepare_loop())
        
        # Generate a synthetic dataset for each repetion, model, etc.
        asyncio.run(GeneratorFlow(self.cfg).run("evaluation"))


def run(cfg):
    EvaluationFlow(cfg).run()