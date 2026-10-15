"""Async generator execution flow backed by subprocess workers."""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import random

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import pandas as pd

from attrs import evolve

from privacypark import utils
from privacypark.core.exceptions import BaseExceptionGroup, PrivacyParkError
from privacypark.datatypes import DomainConfig, Generator, WorkflowConfig
from privacypark.generators.columns import restore_dtypes
from privacypark.generators.devices import available_gpu_count
from privacypark.generators.preprocessing import (
    constant_columns,
    domain_rows,
    get_bounds_from_preprocessor,
    get_domain_from_preprocessor,
    inverse_transform_data,
    population_types,
    transform_data,
)
from privacypark.generators.registry import GeneratorRegistry
from privacypark.generators.worker_runner import GeneratorProcessError, WorkerRunner, terminate_process
from privacypark.modules.base.module import AbstractModule
from privacypark.ui.runtime import INACTIVE_MONITOR, InactiveMonitor, RuntimeMonitor
from privacypark.utils.decorators import checkpoint
from privacypark.utils.pixi import validate_pixi_envs
from privacypark.utils.resources import ResourcePool


if TYPE_CHECKING:
    from collections.abc import Awaitable

    from privacypark.ui.textual import TextualUI


__all__ = [
    "GeneratorFlow",
    "GeneratorProcessError",
    "MissingDomainError",
    "MissingSamplesError",
    "SingleRunGenerator",
    "domain_summary_path",
    "terminate_process",
]


log = logging.getLogger(__name__)


def domain_summary_path(output_dir: Path, dataset_stem: str) -> Path:
    """Return the shared JSON summary path for an input dataset."""
    return output_dir / f"{dataset_stem}.domain.json"


class MissingDomainError(PrivacyParkError, FileNotFoundError):
    """Raised when a sample file has no matching domain alongside it."""

    def __init__(self, sample_path: Path, domain_path: Path) -> None:
        msg = (
            f"No domain file '{domain_path.name}' found next to sample '{sample_path.name}' in "
            f"{sample_path.parent}. Re-run the generation 'preparation' step (delete the '.symlinks.chk' "
            f"checkpoint) to regenerate the domain symlinks, and verify 'dataset.domain' in the workflow "
            f"config matches the dataset files."
        )
        super().__init__(msg)


class MissingSamplesError(PrivacyParkError, FileNotFoundError):
    """Raised when a repetition has no sample to generate from."""

    def __init__(self, rep_folder: Path, rep: int) -> None:
        msg = (
            f"No '*.sample.csv' files in {rep_folder} for repetition {rep}. There is nothing to "
            f"generate from. Delete the checkpoint '{rep_folder / '.symlinks.chk'}'."
        )
        super().__init__(msg)


class SingleRunGenerator:
    """Single generator execution for one sample file and repetition."""

    def __init__(
        self,
        *,
        module_name: str,
        sample_df_path: Path,
        domain_path: Path,
        summary_path: Path,
        generator_config: Generator,
        rep: int,
        synth_count: int | None,
        output_path: Path,
        resource_pool: ResourcePool,
        monitor: RuntimeMonitor | InactiveMonitor = INACTIVE_MONITOR,
        timeout: int | None = None,
        attempts: int = 1,
        shared_scratch: Path | None = None,
    ) -> None:
        self.module_name = module_name
        self.sample_df_path = sample_df_path
        self.domain_path = domain_path
        self.summary_path = summary_path
        self.generator_config = generator_config
        self.rep = rep
        self.synth_count = synth_count
        self.output_path = output_path
        self.output_path.mkdir(parents=True, exist_ok=True)
        self.resource_pool = resource_pool
        self.monitor = monitor
        self.timeout = timeout
        self.attempts = attempts
        self.shared_scratch = shared_scratch
        self.provider_config, _ = GeneratorRegistry.resolve_config(self.generator_config)

    @property
    def run_id(self) -> str:
        sample_key = self.sample_df_path.stem
        return f"{self.module_name}:{self.generator_config.name}:rep={self.rep}:{sample_key}"

    @property
    def worker_log_path(self) -> Path:
        """Return the path where the worker outputs its logs."""
        return self.output_path / f"{self.sample_df_path.stem}.worker.log"

    @property
    def effective_seed(self) -> int | None:
        """Return a seed derived from the workflow seed, repetition, generator, and sample."""
        return utils.derive_seed(self.rep, self.generator_config.name, self.sample_df_path.stem)

    @property
    def profile_path(self) -> Path:
        return self.output_path / f"{self.sample_df_path.stem}.profile.json"

    @functools.cached_property
    def worker(self) -> WorkerRunner:
        """Create a configured worker for this run."""
        return WorkerRunner(
            run_id=self.run_id,
            generator_config=self.generator_config,
            provider_config=self.provider_config,
            rep=self.rep,
            sample_name=self.sample_df_path.stem,
            synth_count=self.synth_count,
            worker_log_path=self.worker_log_path,
            profile_path=self.profile_path,
            resource_pool=self.resource_pool,
            monitor=self.monitor,
            seed=self.effective_seed,
            timeout=self.timeout,
            attempts=self.attempts,
            shared_scratch=self.shared_scratch,
        )

    async def run_generator_process(
        self,
        data: pd.DataFrame,
        *,
        bounds: dict[str, dict[str, object]] | None = None,
        domain: dict[str, int] | None = None,
    ) -> pd.DataFrame:
        """Delegate encoded data to a subprocess worker."""
        return await self.worker.run_generator_process(data, bounds=bounds, domain=domain)

    @checkpoint(relative_path="{self.sample_df_path.stem}.encoded.parquet")
    async def generate_from_encoded_data(
        self, encoded_data: pd.DataFrame, preprocessor: object, constant_names: list[str]
    ) -> pd.DataFrame:
        """Run the worker on encoded data (with provided constant columns discarded)."""
        data = encoded_data.drop(columns=constant_names)
        bounds = domain = None
        if self.provider_config.needs_bounds:
            bounds = get_bounds_from_preprocessor(
                data, preprocessor, allow_missing=self.provider_config.bounds_allow_missing
            )
            log.info("[%s] Using bounds from the preprocessor: %s", self.run_id, bounds)
        if self.provider_config.needs_domain:
            domain = get_domain_from_preprocessor(preprocessor)
            domain = {column: domain[column] for column in data}
            log.info("[%s] Using domain from the preprocessor: %s", self.run_id, domain)

        return await self.run_generator_process(data, bounds=bounds, domain=domain)

    @checkpoint(relative_path="{self.sample_df_path.stem}.synthetic.csv", no_reload=True)
    async def run(self) -> pd.DataFrame:
        """Prepare the sample, generate data, and restore column values and types."""
        async with self.worker.reserve():
            return await self._run()

    async def _run(self) -> pd.DataFrame:
        domain = DomainConfig.from_json_string(self.domain_path.read_text())
        # Read and prepare input in worker threads so startup remains responsive to cancellation.
        read_csv = functools.partial(pd.read_csv, float_precision="round_trip", keep_default_na=False, na_values=[""])
        summary = json.loads(await asyncio.to_thread(self.summary_path.read_text, encoding="utf-8"))
        fit_rows = await asyncio.to_thread(domain_rows, summary)
        # Keep text labels such as "01" unchanged when reading the sample.
        text_dtypes = dict.fromkeys(fit_rows.select_dtypes(exclude=["number", "bool"]).columns, str)
        sample_df = await asyncio.to_thread(read_csv, self.sample_df_path, dtype=text_dtypes)

        encoded_data, preprocessor = await asyncio.to_thread(
            transform_data,
            sample_df,
            domain,
            self.provider_config.nominal_encoder,
            self.provider_config.continuous_encoder,
            self.effective_seed,
            summary=summary,
        )
        constant_values = await asyncio.to_thread(constant_columns, encoded_data, preprocessor, fit_rows, sample_df)
        encoded_columns = list(preprocessor.get_feature_names_out())
        count = len(sample_df) if self.synth_count is None else self.synth_count
        if self.synth_count == 0 or len(constant_values) == len(encoded_columns):
            log.info(
                "[%s] Skipping generation: synth_count is 0 or every column is constant or entirely missing",
                self.run_id,
            )
            generated_data = pd.DataFrame(constant_values, index=range(count), columns=encoded_columns)
        else:
            if constant_values:
                log.info(
                    "[%s] Excluding constant or entirely missing columns from generation: %s",
                    self.run_id,
                    list(constant_values),
                )
            generated_data = await self.generate_from_encoded_data(encoded_data, preprocessor, list(constant_values))
            if constant_values:
                generated_data = generated_data.assign(**constant_values)[encoded_columns]
        profile = self.worker.active_profile
        if profile.status == "running" and self.profile_path.exists():
            cached_profile = json.loads(self.profile_path.read_text(encoding="utf-8"))
            profile.phases = cached_profile.get("phases", {}) | profile.phases
            profile.metadata.update(cached_profile.get("metadata", {}))
        metadata = profile.metadata
        metadata.update(
            {
                "constant_columns": list(constant_values),
                "rows_requested": count,
                "rows_returned": len(generated_data),
            }
        )
        decoded = inverse_transform_data(generated_data, preprocessor, metadata=metadata)
        result, failed_columns = restore_dtypes(*population_types(decoded, sample_df.dtypes, summary))
        if profile.status == "succeeded":
            profile.write(self.profile_path)
        if failed_columns:
            log.warning(
                "[%s] Could not restore data types for columns %s; keeping their generated values and types",
                self.run_id,
                ", ".join(failed_columns),
            )
        return result


class GeneratorFlow(AbstractModule):
    """Module helper that drives all configured generators."""

    def __init__(
        self,
        module_name: str,
        cfg: WorkflowConfig,
        ui: TextualUI | None,
    ) -> None:
        super().__init__(module_name, cfg, ui)

        module = cfg.modules.generation
        assert module is not None

        self.reps = module.reps
        self.synth_count = module.synth_count
        self.output_path = Path(module.output_path)
        num_cpus = cfg.settings.num_cpus if cfg.settings.num_cpus is not None else max(1, os.cpu_count() or 1)
        num_gpus = cfg.settings.num_gpus if cfg.settings.num_gpus is not None else available_gpu_count()
        self.monitor = ui.monitor if ui is not None and ui.monitor is not None else INACTIVE_MONITOR
        self.resource_pool = ResourcePool(num_gpus=num_gpus, num_cpus=num_cpus)
        self.monitor.set_resource_source(self.resource_pool.snapshot)
        self.timeout = cfg.settings.timeout
        self.attempts = cfg.settings.attempts

    def _find_samples(self) -> list[tuple[int, Path, Path, Path]]:
        """Check every sample before starting any run, to catch missing files early."""
        samples = []
        for rep in range(self.reps):
            rep_folder = self.output_path / f"rep={rep}"
            sample_paths = sorted(rep_folder.glob("*.sample.csv"))
            log.debug("rep=%d: found %d sample(s)", rep, len(sample_paths))
            if not sample_paths:
                raise MissingSamplesError(rep_folder, rep)
            for sample_df_path in sample_paths:
                domain_path = sample_df_path.with_name(sample_df_path.name + ".json")
                if not domain_path.exists():
                    raise MissingDomainError(sample_df_path, domain_path)
                samples.append((rep, rep_folder, sample_df_path, domain_path))
        return samples

    def _build_runners(
        self, generator_config: Generator, samples: list[tuple[int, Path, Path, Path]], shared_scratch: Path
    ) -> list[SingleRunGenerator]:
        # Instantiate the actor once, so a typo in the parameters fails before any run starts
        provider_config, model_name = GeneratorRegistry.resolve_config(generator_config)
        provider_config.actor(
            model_name, generator_config.model_params, generator_config.fit_params, generator_config.gen_params
        )
        return [
            SingleRunGenerator(
                module_name=self.name,
                sample_df_path=sample_df_path,
                domain_path=domain_path,
                summary_path=domain_summary_path(self.output_path, sample_df_path.name.removesuffix(".sample.csv")),
                generator_config=generator_config,
                rep=rep,
                synth_count=self.synth_count,
                output_path=rep_folder / f"model={generator_config.name}",
                resource_pool=self.resource_pool,
                monitor=self.monitor,
                timeout=generator_config.timeout if generator_config.timeout is not None else self.timeout,
                attempts=self.attempts,
                shared_scratch=shared_scratch,
            )
            for rep, rep_folder, sample_df_path, domain_path in samples
        ]

    async def _run_and_mark_done(self, runner: SingleRunGenerator) -> pd.DataFrame:
        """Run one task, then mark it done in the pool even if it never acquired resources."""
        try:
            return await runner.run()
        finally:
            await self.resource_pool.task_done(runner.run_id)

    async def run_each(self, generator_name: str, tasks: list[Awaitable[pd.DataFrame]]) -> None:
        log.debug("[%s] Queued %d generator task(s)", generator_name, len(tasks))
        await self._collect_futures_with_progress(tasks, generator_name)

    async def run(self) -> None:
        await asyncio.to_thread(
            validate_pixi_envs,
            GeneratorRegistry.iter_pixi_envs(self.cfg.generators.values(), has_gpus=self.resource_pool.has_gpus),
        )
        samples = self._find_samples()
        with TemporaryDirectory(prefix="privacypark-shared-") as shared_scratch:
            runners = {
                generator_name: self._build_runners(
                    evolve(generator, name=generator_name), samples, Path(shared_scratch)
                )
                for generator_name, generator in self.cfg.generators.items()
            }
            self.resource_pool.plan(
                (runner.run_id, runner.provider_config.num_gpus, runner.provider_config.num_cpus)
                for generator_runners in runners.values()
                for runner in generator_runners
            )
            # Start runs in a random order, so one generator's runs do not all peak at the same time
            order = [runner for generator_runners in runners.values() for runner in generator_runners]
            random.shuffle(order)
            started = {runner.run_id: asyncio.create_task(self._run_and_mark_done(runner)) for runner in order}
            tasks = [
                self.run_each(generator_name, [started[runner.run_id] for runner in generator_runners])
                for generator_name, generator_runners in runners.items()
            ]
            # Isolate generators: a failed generator should not cancel the others
            results = await asyncio.gather(*tasks, return_exceptions=True)
        # We use BaseException so that asyncio.CancelledError also counts as a failure
        failures = {
            generator_name: result
            for generator_name, result in zip(runners.keys(), results, strict=True)
            if isinstance(result, BaseException)
        }
        for generator_name, failure in failures.items():
            log.error("Generator '%s' failed: %s", generator_name, failure)
        if failures:
            msg = f"{len(failures)}/{len(tasks)} generator(s) failed"
            raise BaseExceptionGroup(msg, list(failures.values()))
