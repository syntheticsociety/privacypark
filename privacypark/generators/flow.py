"""Async generator execution flow backed by subprocess workers."""

from __future__ import annotations

import asyncio
import json
import logging
import os

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import pandas as pd

from attrs import evolve

from privacypark import utils
from privacypark.datatypes import DomainConfig, Generator, WorkflowConfig
from privacypark.generators.preprocessing import get_bounds_from_preprocessor, inverse_transform_data, transform_data
from privacypark.generators.registry import GeneratorRegistry
from privacypark.modules.base.module import AbstractModule
from privacypark.utils.decorators import checkpoint
from privacypark.utils.pixi import pixi_command
from privacypark.utils.resources import ResourcePool
from privacypark.utils.stream_pipe import StreamPipe


if TYPE_CHECKING:
    from privacypark.ui.textual import TextualUI


log = logging.getLogger(__name__)
process_log = logging.getLogger("privacypark.process")
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class SampleDomainMismatchError(ValueError):
    """Raised when a rep folder has a different number of sample and domain files."""

    def __init__(self, rep_folder: Path, sample_paths: list[Path], domain_paths: list[Path]) -> None:
        samples = ", ".join(p.name for p in sample_paths) or "(none)"
        domains = ", ".join(p.name for p in domain_paths) or "(none)"
        msg = (
            f"Sample/domain mismatch in {rep_folder}: found {len(sample_paths)} '*.sample.csv' file(s) "
            f"but {len(domain_paths)} '*.sample.csv.json' domain file(s); each sample needs exactly one domain "
            f"(paired by sorted filename order).\n"
            f"  samples: [{samples}]\n"
            f"  domains: [{domains}]\n"
            f"Re-run the generation 'preparation' step (delete the '.symlinks.chk' checkpoint) to regenerate the "
            f"domain symlinks, and verify 'dataset.domain' in the workflow config matches the dataset files."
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
        generator_config: Generator,
        rep: int,
        synth_count: int,
        output_path: Path,
        resource_pool: ResourcePool,
    ) -> None:
        self.module_name = module_name
        self.sample_df_path = sample_df_path
        self.domain_path = domain_path
        self.generator_config = generator_config
        self.rep = rep
        self.synth_count = synth_count
        self.output_path = output_path
        self.output_path.mkdir(parents=True, exist_ok=True)
        self.resource_pool = resource_pool

        self.provider_config, _ = GeneratorRegistry.resolve_config(self.generator_config)

    @property
    def run_id(self) -> str:
        sample_key = self.sample_df_path.stem
        return f"{self.module_name}:{self.generator_config.name}:rep={self.rep}:{sample_key}"

    def _build_worker_command(
        self,
        *,
        input_path: Path,
        output_path: Path,
        bounds: dict[str, dict[str, object]] | None = None,
    ) -> list[str]:
        command = [
            *pixi_command(self.provider_config.pixi_env),
            "-m",
            "privacypark.generators.worker",
            "--model",
            self.generator_config.model,
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--seed",
            str(utils.random.RANDOM_SEED or 0),
            "--seed-offset",
            str(self.rep),
        ]

        if self.synth_count:
            command.extend(["--count", str(self.synth_count)])

        for flag, payload in (
            ("--model-params", self.generator_config.model_params),
            ("--fit-params", self.generator_config.fit_params),
            ("--gen-params", self.generator_config.gen_params),
        ):
            if payload:
                command.extend([flag, json.dumps(payload)])

        if bounds:
            command.extend(["--bounds", json.dumps(bounds)])

        return command

    async def run_generator_subprocess(
        self,
        data: pd.DataFrame,
        *,
        bounds: dict[str, dict[str, object]] | None = None,
    ) -> pd.DataFrame:
        """Run one generator worker subprocess and return its encoded output."""
        with TemporaryDirectory(prefix="privacypark-generator-") as temp_dir:
            input_path = Path(temp_dir) / "input.parquet"
            output_path = Path(temp_dir) / "output.parquet"
            data.to_parquet(input_path, index=False)

            command = self._build_worker_command(input_path=input_path, output_path=output_path, bounds=bounds)
            env = os.environ.copy()
            env.update(self.provider_config.env_vars)

            name = self.generator_config.name
            run_id = self.run_id
            gpus = float(self.provider_config.num_gpus)
            cpus = float(self.provider_config.num_cpus)
            requested_cpus = 0 if cpus <= 0 else max(1, round(cpus))
            if self.resource_pool.monitor is not None:
                self.resource_pool.monitor.register_process(
                    run_id=run_id,
                    module_name=self.module_name,
                    group_name=name or self.generator_config.model,
                    provider_model=self.generator_config.model,
                    rep=self.rep,
                    sample_name=self.sample_df_path.stem,
                    requested_gpus=gpus,
                    requested_cpus=requested_cpus,
                    command=command,
                )
            log.debug("[%s] Waiting for resources (gpus=%g, cpus=%g)", name, gpus, cpus)
            try:
                async with self.resource_pool.acquire(
                    num_gpus=gpus,
                    num_cpus=cpus,
                    job_id=run_id,
                ) as gpu_id:
                    if gpu_id is not None:
                        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
                    log.debug(
                        "[%s] Resources acquired (GPU=%s), launching subprocess: %s", name, gpu_id, " ".join(command)
                    )
                    try:
                        process = await asyncio.create_subprocess_exec(
                            *command,
                            cwd=PROJECT_ROOT,
                            env=env,
                            stdout=asyncio.subprocess.PIPE,
                            stderr=asyncio.subprocess.PIPE,
                        )
                    except Exception as exc:
                        if self.resource_pool.monitor is not None:
                            self.resource_pool.monitor.mark_process_failed(run_id=run_id, error=str(exc))
                        raise

                    if self.resource_pool.monitor is not None:
                        self.resource_pool.monitor.mark_process_started(run_id=run_id, pid=process.pid)

                    log.debug("[%s] Subprocess started (pid=%s), waiting for completion", name, process.pid)
                    stdout_task = asyncio.create_task(
                        StreamPipe(run_id, "stdout", self.resource_pool).stream(process.stdout)
                    )
                    stderr_task = asyncio.create_task(
                        StreamPipe(run_id, "stderr", self.resource_pool).stream(process.stderr)
                    )
                    completed_returncode: int | None = None
                    completed_returncode = await process.wait()

                    stdout_lines, stderr_lines = await asyncio.gather(stdout_task, stderr_task)
                    completed_returncode = (
                        process.returncode if process.returncode is not None else completed_returncode
                    )
                    if completed_returncode != 0:
                        error_output = "\n".join(line for line in (*stderr_lines, *stdout_lines) if line).strip()
                        if not error_output:
                            error_output = f"exit code {completed_returncode}"
                        if self.resource_pool.monitor is not None:
                            self.resource_pool.monitor.mark_process_failed(
                                run_id=run_id,
                                error=error_output,
                                returncode=completed_returncode,
                            )
                    log.debug("[%s] Subprocess finished (pid=%s, rc=%s)", name, process.pid, completed_returncode)

                stdout_text = "\n".join(line for line in stdout_lines if line).strip()
                stderr_text = "\n".join(line for line in stderr_lines if line).strip()

                if completed_returncode != 0:
                    error_output = stderr_text or stdout_text or f"exit code {completed_returncode}"
                    log.error("Generator subprocess failed for %s: %s", self.generator_config.name, error_output)
                    raise RuntimeError(error_output)  # noqa: TRY301

                if stdout_text:
                    log.debug("Generator %s stdout:\n%s", self.generator_config.name, stdout_text)
                if stderr_text:
                    log.debug("Generator %s stderr:\n%s", self.generator_config.name, stderr_text)

                result = pd.read_parquet(output_path)
                if self.resource_pool.monitor is not None:
                    self.resource_pool.monitor.mark_process_finished(
                        run_id=run_id, returncode=completed_returncode or 0
                    )
            except Exception as exc:
                if self.resource_pool.monitor is not None and not isinstance(exc, RuntimeError):
                    self.resource_pool.monitor.mark_process_failed(run_id=run_id, error=str(exc))
                raise

            return result

    @checkpoint(relative_path="{self.sample_df_path.stem}.encoded.parquet")
    async def generate_encoded_data(self, data: pd.DataFrame, preprocessor: object) -> pd.DataFrame:
        """Generate encoded synthetic data in a subprocess."""
        bounds = None
        if self.provider_config.actor_class_name == "DPartActor":
            bounds = get_bounds_from_preprocessor(data, preprocessor)
            log.info("Using DPart bounds: %s", bounds)

        return await self.run_generator_subprocess(data, bounds=bounds)

    @checkpoint(relative_path="{self.sample_df_path.stem}.synthetic.csv", no_reload=True)
    async def run(self) -> pd.DataFrame:
        """Run the complete synthetic data generation pipeline."""
        domain = DomainConfig.from_json_string(self.domain_path.read_text())
        sample_df = pd.read_csv(self.sample_df_path)

        data, preprocessor = transform_data(
            sample_df, domain, self.provider_config.nominal_encoder, self.provider_config.continuous_encoder
        )
        encoded_data = await self.generate_encoded_data(data, preprocessor)
        return inverse_transform_data(encoded_data, preprocessor)


class GeneratorFlow(AbstractModule):
    """Module helper that drives all configured generators."""

    def __init__(
        self,
        module_name: str,
        cfg: WorkflowConfig,
        ui: TextualUI | None,
    ) -> None:
        super().__init__(module_name, cfg, ui)

        module_name_short = module_name.rsplit(".", maxsplit=1)[-1]
        module = getattr(cfg.modules, module_name_short)
        self.reps = module.reps
        self.synth_count = module.synth_count
        self.output_path = Path(module.output_path)  # Add after super().__init__
        num_cpus = cfg.settings.num_cpus or max(1, os.cpu_count() or 1)
        num_gpus = cfg.settings.num_gpus or 0
        monitor = ui.monitor if ui is not None else None
        self.resource_pool = ResourcePool(num_gpus=num_gpus, num_cpus=num_cpus, monitor=monitor)

    async def run_each(self, generator_config: Generator) -> None:
        futures = []
        for rep in range(self.reps):
            rep_folder = self.output_path / f"rep={rep}"
            all_sample_paths = sorted(rep_folder.glob("*.sample.csv"))
            all_domain_paths = sorted(rep_folder.glob("*.sample.csv.json"))

            log.debug(
                "[%s] rep=%d: found %d sample(s) and %d domain(s)",
                generator_config.name,
                rep,
                len(all_sample_paths),
                len(all_domain_paths),
            )

            if len(all_sample_paths) != len(all_domain_paths):
                raise SampleDomainMismatchError(rep_folder, all_sample_paths, all_domain_paths)

            for sample_df_path, domain_path in zip(all_sample_paths, all_domain_paths, strict=True):
                single_run = SingleRunGenerator(
                    module_name=self.name,
                    sample_df_path=sample_df_path,
                    domain_path=domain_path,
                    generator_config=generator_config,
                    rep=rep,
                    synth_count=self.synth_count,
                    output_path=rep_folder / f"model={generator_config.name}",
                    resource_pool=self.resource_pool,
                )
                futures.append(single_run.run())

        log.debug("[%s] Queued %d generator task(s)", generator_config.name, len(futures))
        await self._collect_futures_with_progress(futures, generator_config.name)

    async def run(self) -> None:
        tasks = [
            self.run_each(evolve(generator, name=generator_name))
            for generator_name, generator in self.cfg.generators.items()
        ]
        if hasattr(asyncio, "TaskGroup"):
            async with asyncio.TaskGroup() as task_group:
                for task in tasks:
                    task_group.create_task(task)
            return
        await asyncio.gather(*tasks)
