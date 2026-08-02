"""Async generator execution flow backed by subprocess workers."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import signal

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
from privacypark.utils.pixi import pixi_command, validate_pixi_envs
from privacypark.utils.resources import ResourcePool
from privacypark.utils.stream_pipe import StreamPipe


if TYPE_CHECKING:
    from privacypark.ui.textual import TextualUI


log = logging.getLogger(__name__)
process_log = logging.getLogger("privacypark.process")
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _restore_source_dtypes(data: pd.DataFrame, dtypes: pd.Series) -> tuple[pd.DataFrame, list[str]]:
    """Cast each column back to its original data type.

    Integer and boolean columns are rounded first: encoders return floats, and
    casting a value like 0.3 straight to bool would turn it into True instead
    of the nearest original value, False. A column that cannot be cast (for
    example an integer column that now contains NaN) keeps its current type.

    Returns the DataFrame and the names of the columns that could not be cast.
    """
    failed_columns: list[str] = []
    for column, dtype in dtypes.items():
        try:
            needs_rounding = pd.api.types.is_integer_dtype(dtype) or pd.api.types.is_bool_dtype(dtype)
            values = data[column].round() if needs_rounding else data[column]
            data[column] = values.astype(dtype)
        except (TypeError, ValueError):  # noqa: PERF203
            log.warning("Could not restore the original data type for column %s", column)
            failed_columns.append(column)
    return data, failed_columns


class MissingDomainError(FileNotFoundError):
    """Raised when a sample file has no matching domain alongside it."""

    def __init__(self, sample_path: Path, domain_path: Path) -> None:
        msg = (
            f"No domain file '{domain_path.name}' found next to sample '{sample_path.name}' in "
            f"{sample_path.parent}. Re-run the generation 'preparation' step (delete the '.symlinks.chk' "
            f"checkpoint) to regenerate the domain symlinks, and verify 'dataset.domain' in the workflow "
            f"config matches the dataset files."
        )
        super().__init__(msg)


def _signal_process_group(process: asyncio.subprocess.Process, sig: signal.Signals) -> None:
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        with contextlib.suppress(ProcessLookupError):
            process.send_signal(sig)


async def terminate_process(process: asyncio.subprocess.Process, *, grace: float = 5.0) -> None:
    """Terminate a still-running process, escalating to SIGKILL, so shutdown doesn't orphan it."""
    if process.returncode is not None:
        return
    _signal_process_group(process, signal.SIGTERM)
    try:
        await asyncio.wait_for(process.wait(), timeout=grace)
    except TimeoutError:
        _signal_process_group(process, signal.SIGKILL)
        with contextlib.suppress(ProcessLookupError):
            await process.wait()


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

    @property
    def effective_seed(self) -> int | None:
        """Return a seed derived from the workflow seed, repetition, generator, and sample."""
        return utils.derive_seed(self.rep, self.generator_config.name, self.sample_df_path.stem)

    def _build_worker_command(
        self,
        *,
        input_path: Path,
        output_path: Path,
        seed: int | None,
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
        ]

        if seed is not None:
            command.extend(["--seed", str(seed)])

        if utils.random.STRICT_DETERMINISM:
            command.append("--strict")

        if self.synth_count is not None:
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
            await asyncio.to_thread(data.to_parquet, input_path, index=False)

            seed = self.effective_seed
            log.info("[%s] Effective seed: %s", self.run_id, seed)
            command = self._build_worker_command(
                input_path=input_path, output_path=output_path, seed=seed, bounds=bounds
            )
            env = os.environ.copy()
            env.update(self.provider_config.env_vars)
            if seed is not None:
                env.setdefault("PYTHONHASHSEED", str(seed))
                env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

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
            failure_marked = False
            try:
                async with self.resource_pool.acquire(
                    num_gpus=gpus,
                    num_cpus=cpus,
                    job_id=run_id,
                    gpu_optional=self.provider_config.gpu_optional,
                ) as gpu_id:
                    if gpu_id is not None:
                        env["CUDA_VISIBLE_DEVICES"] = self.resource_pool.cuda_visible_device(gpu_id)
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
                            # Own session/process group so terminate_process can kill the whole `pixi run` process tree
                            start_new_session=True,
                        )
                    except Exception as exc:
                        if self.resource_pool.monitor is not None:
                            self.resource_pool.monitor.mark_process_failed(run_id=run_id, error=str(exc))
                            failure_marked = True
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
                    try:
                        completed_returncode = await process.wait()
                        stdout_lines, stderr_lines = await asyncio.gather(stdout_task, stderr_task)
                    finally:
                        # Unwinding with the child still alive (e.g. the worker loop was cancelled on
                        # UI quit) would reparent/orphan a long-running GPU job — terminate it instead.
                        if process.returncode is None:
                            stdout_task.cancel()
                            stderr_task.cancel()
                            await terminate_process(process)
                            if self.resource_pool.monitor is not None:
                                self.resource_pool.monitor.mark_process_failed(run_id=run_id, error="cancelled")
                                failure_marked = True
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
                            failure_marked = True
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
                if self.resource_pool.monitor is not None and not failure_marked:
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
        # Off-thread so many queued runs don't block the event loop (and cancellation) at startup
        sample_df = await asyncio.to_thread(pd.read_csv, self.sample_df_path)

        data, preprocessor = await asyncio.to_thread(
            transform_data,
            sample_df,
            domain,
            self.provider_config.nominal_encoder,
            self.provider_config.continuous_encoder,
        )
        encoded_data = await self.generate_encoded_data(data, preprocessor)
        result, failed_columns = _restore_source_dtypes(
            inverse_transform_data(encoded_data, preprocessor), sample_df.dtypes
        )
        if failed_columns:
            log.warning(
                "[%s] Could not restore the original data types for column(s) %s; "
                "the synthetic CSV keeps them in their generated form (for example, whole numbers written as 2.0)",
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

        module_name_short = module_name.rsplit(".", maxsplit=1)[-1]
        module = getattr(cfg.modules, module_name_short)
        self.reps = module.reps
        self.synth_count = module.synth_count
        self.output_path = Path(module.output_path)  # Add after super().__init__
        num_cpus = cfg.settings.num_cpus if cfg.settings.num_cpus is not None else max(1, os.cpu_count() or 1)
        num_gpus = cfg.settings.num_gpus
        if num_gpus is None:
            import torch

            num_gpus = torch.cuda.device_count()
        monitor = ui.monitor if ui is not None else None
        self.resource_pool = ResourcePool(num_gpus=num_gpus, num_cpus=num_cpus, monitor=monitor)

    async def run_each(self, generator_config: Generator) -> None:
        futures = []
        for rep in range(self.reps):
            rep_folder = self.output_path / f"rep={rep}"
            all_sample_paths = sorted(rep_folder.glob("*.sample.csv"))

            log.debug(
                "[%s] rep=%d: found %d sample(s)",
                generator_config.name,
                rep,
                len(all_sample_paths),
            )

            for sample_df_path in all_sample_paths:
                # The domain is keyed by the same stem as the sample (see create_samples).
                domain_path = sample_df_path.with_name(sample_df_path.name + ".json")
                if not domain_path.exists():
                    raise MissingDomainError(sample_df_path, domain_path)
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
        validate_pixi_envs(GeneratorRegistry.iter_pixi_envs(self.cfg.generators.values()))
        tasks = [
            self.run_each(evolve(generator, name=generator_name))
            for generator_name, generator in self.cfg.generators.items()
        ]
        # Isolate generators: a failure in one must not cancel the others
        results = await asyncio.gather(*tasks, return_exceptions=True)
        failures = [result for result in results if isinstance(result, Exception)]
        if failures:
            msg = f"{len(failures)}/{len(tasks)} generator(s) failed"
            raise ExceptionGroup(msg, failures)  # noqa: F821  # orchestration only, runs on 3.14
