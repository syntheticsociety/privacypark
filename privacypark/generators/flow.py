"""Async generator execution flow backed by subprocess workers."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import random
import shlex
import signal
import time

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import pandas as pd

from attrs import evolve

from privacypark import utils
from privacypark.core.exceptions import BaseExceptionGroup, PrivacyParkError
from privacypark.datatypes import DomainConfig, Generator, WorkflowConfig
from privacypark.generators.columns import ensure_parquet_dtypes, restore_dtypes
from privacypark.generators.devices import available_gpu_count
from privacypark.generators.preprocessing import (
    get_bounds_from_preprocessor,
    get_domain_from_preprocessor,
    inverse_transform_data,
    transform_data,
)
from privacypark.generators.profiling import WORKER_TIMINGS_NAME, RunProfile, WorkerTimings
from privacypark.generators.registry import GeneratorRegistry
from privacypark.generators.worker import PARENT_PID_ENV, WORKER_LOG_PREFIX, WorkerParams
from privacypark.modules.base.module import AbstractModule
from privacypark.utils.decorators import checkpoint
from privacypark.utils.pixi import pixi_command, validate_pixi_envs
from privacypark.utils.resources import ResourcePool
from privacypark.utils.stream_pipe import OutputReader


if TYPE_CHECKING:
    from collections.abc import Awaitable

    from privacypark.ui.textual import TextualUI


log = logging.getLogger(__name__)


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


def _failure_outcome(return_code: int | None) -> str:
    if return_code == -signal.SIGABRT:
        return "abort"
    if return_code is not None and return_code < 0:
        return "killed"  # no information about provenance, so generic label
    return "error"


class GeneratorProcessError(PrivacyParkError, RuntimeError):
    """A generator process failed."""

    def __init__(self, message: str, return_code: int, outcome: str | None = None) -> None:
        self.return_code = return_code
        self.outcome = outcome or _failure_outcome(return_code)
        super().__init__(message)

    @property
    def transient(self) -> bool:
        """Whether the process was stopped from outside (signal like OOM or timeout).
        Aims to ignore Python errors that are more likely deterministic, and not worth another attempt."""
        return self.outcome in {"timeout", "killed", "abort"}


#: Seconds to wait before a retry, with jitter, so workers that peaked together don't do so again
RETRY_DELAY = 30.0


_FRAMEWORK_ENV_PREFIXES = ("XLA_", "TF_", "OMP_", "MKL_", "CUDA_")
_logged_env_providers: set[str] = set()


def _set_env(values: dict[str, str], name: str, value: str) -> None:
    """Set environment variables. For XLA_FLAGS, append rather than overwrite so that we preserve
    the contributions of provider's config dicts."""
    if name == "XLA_FLAGS" and values.get(name):
        value = f"{values[name]} {value}"
    values[name] = value


def _signal_reason(signal_number: int) -> str:
    """Describe why a worker process was killed, given the signal that ended it."""
    try:
        name = signal.Signals(signal_number).name
    except ValueError:
        name = f"signal {signal_number}"
    if signal_number == signal.SIGKILL:
        return (
            f"The generator process was killed by {name}. PrivacyPark itself only sends SIGKILL while shutting "
            "down a cancelled run, so this is most likely an out-of-memory kill: consider reducing the number "
            "of generators running at once (settings.num_cpus)."
        )
    return f"The generator process was killed by {name}."


TERMINATE_GRACE_SECONDS = 5.0


def _signal_process_group(process: asyncio.subprocess.Process, sig: signal.Signals) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, sig)


async def terminate_process(process: asyncio.subprocess.Process) -> None:
    """Terminate a still-running process, escalating to SIGKILL, so shutdown doesn't orphan it."""
    if process.returncode is not None:
        return
    _signal_process_group(process, signal.SIGTERM)
    try:
        await asyncio.wait_for(process.wait(), timeout=TERMINATE_GRACE_SECONDS)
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
        synth_count: int | None,
        output_path: Path,
        resource_pool: ResourcePool,
        timeout: int | None = None,
        attempts: int = 1,
        shared_scratch: Path | None = None,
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

    def _build_worker_command(
        self,
        *,
        params_path: Path,
    ) -> list[str]:
        return [
            *pixi_command(self.provider_config.env_for(has_gpus=self.resource_pool.has_gpus)),
            "-m",
            "privacypark.generators.worker",
            str(params_path),
        ]

    async def _write_input(
        self,
        data: pd.DataFrame,
        temp_path: Path,
        *,
        bounds: dict[str, dict[str, object]] | None = None,
        domain: dict[str, int] | None = None,
    ) -> tuple[Path, Path, int | None]:
        input_path = temp_path / "input.parquet"
        output_path = temp_path / "output.parquet"
        params_path = temp_path / "params.json"
        await asyncio.to_thread(ensure_parquet_dtypes(data).to_parquet, input_path, index=False)

        seed = self.effective_seed
        params = WorkerParams(
            model=self.generator_config.model,
            input=str(input_path),
            output=str(output_path),
            seed=seed,
            strict=utils.random.STRICT_DETERMINISM,
            count=self.synth_count,
            model_params=self.generator_config.model_params,
            fit_params=self.generator_config.fit_params,
            gen_params=self.generator_config.gen_params,
            bounds=bounds,
            domain=domain,
        )
        await asyncio.to_thread(params_path.write_text, params.to_json(), encoding="utf-8")
        return params_path, output_path, seed

    def _provider_env_vars(self, scratch: Path) -> dict[str, str]:
        """Return this provider's environment variables: env_vars, cpu_env_vars and deterministic_env_vars
        merged, plus memory caps when the provider gets a fraction of a GPU."""
        values = dict(self.provider_config.env_vars)
        if not self.resource_pool.has_gpus or self.provider_config.num_gpus == 0:
            for name, value in self.provider_config.cpu_env_vars.items():
                _set_env(values, name, value.replace("{scratch}", str(scratch)))
        if utils.random.STRICT_DETERMINISM:
            for name, value in self.provider_config.deterministic_env_vars.items():
                _set_env(values, name, value)
        share = float(self.provider_config.num_gpus)
        if 0 < share < 1:
            # Without a cap, JAX preallocates ~75% of the device per process; torch applies the
            # fraction itself in the worker
            values["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
            values["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(share)
            values["PRIVACYPARK_GPU_MEMORY_FRACTION"] = str(share)
        return values

    def _worker_environment(self, seed: int | None, *, scratch: Path) -> dict[str, str]:
        # Drop inherited framework variables
        env = {name: value for name, value in os.environ.items() if not name.startswith(_FRAMEWORK_ENV_PREFIXES)}
        provider_values = self._provider_env_vars(scratch)
        provider = self.generator_config.model.split(":", 1)[0]
        if provider not in _logged_env_providers:
            _logged_env_providers.add(provider)
            log.debug("[%s] Worker environment values: %s", provider, provider_values)
        env.update(provider_values)
        env[PARENT_PID_ENV] = str(os.getpid())
        if seed is not None:
            # Override any inherited value; CI runners often export PYTHONHASHSEED=random
            env["PYTHONHASHSEED"] = str(seed)
            env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        # Pin BLAS threads to the reserved CPUs to avoid workers from spawning too many threads. Ignored by XLA-CPU.
        threads = str(max(1, int(self.provider_config.num_cpus)))
        for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[variable] = threads
        return env

    async def _start_process(
        self,
        command: list[str],
        env: dict[str, str],
        gpu_id: int | None,
        *,
        cwd: Path,
    ) -> asyncio.subprocess.Process:
        log.debug(
            "[%s] Resources ready (GPU=%s), starting process: %s",
            self.generator_config.name,
            gpu_id,
            shlex.join(command),
        )
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=cwd,
            env=env,
            stdin=asyncio.subprocess.DEVNULL,  # ensure a worker doesn't hang on a prompt (e.g. license to accept)
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            # Start a group so cancellation also stops pixi and its child process.
            start_new_session=True,
        )
        self.resource_pool.monitor.mark_process_started(run_id=self.run_id, process_id=process.pid)
        return process

    @property
    def profile_path(self) -> Path:
        return self.output_path / f"{self.sample_df_path.stem}.profile.json"

    def _rotate_worker_log(self) -> Path:
        """Rotate and rename an existing worker log with a timestamp suffix."""
        suffix = time.strftime("%Y%m%d-%H%M%S")
        for path in (self.worker_log_path, self.profile_path):
            if path.exists():
                path.rename(path.with_name(f"{path.name}.{suffix}"))
        return self.worker_log_path

    async def _wait_for_process(self, process: asyncio.subprocess.Process) -> tuple[int, OutputReader, OutputReader]:
        log.debug(
            "[%s] Process started (id=%s), waiting for completion",
            self.generator_config.name,
            process.pid,
        )
        log_path = self._rotate_worker_log()
        stdout = OutputReader(self.run_id, "stdout", log_path=log_path)
        stderr = OutputReader(self.run_id, "stderr", log_path=log_path, mark_prefix=WORKER_LOG_PREFIX)
        stdout_task = asyncio.create_task(stdout.read(process.stdout))
        stderr_task = asyncio.create_task(stderr.read(process.stderr))
        try:
            return_code = await process.wait()
            await asyncio.gather(stdout_task, stderr_task)
        except BaseException:
            stdout_task.cancel()
            stderr_task.cancel()
            if process.returncode is None:
                await terminate_process(process)
            await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
            raise
        return return_code, stdout, stderr

    async def _run_until_timeout(self, process: asyncio.subprocess.Process) -> tuple[int, OutputReader, OutputReader]:
        """Wait for the process, giving up after the configured timeout so one blocked run cannot block the rest of the queue."""
        try:
            return await asyncio.wait_for(self._wait_for_process(process), timeout=self.timeout)
        except TimeoutError:
            # _wait_for_process was cancelled by the timeout and has already killed the process.
            message = f"The generator process did not finish within {self.timeout}s and was stopped."
            log.error(  # noqa: TRY400 (no need for the stack)
                "[%s] Cancelled: %s Raise 'settings.timeout' to give it longer. Worker output so far: %s",
                self.run_id,
                message,
                self.worker_log_path,
            )
            raise GeneratorProcessError(message, process.returncode or -signal.SIGKILL, outcome="timeout") from None

    async def _load_result(
        self,
        output_path: Path,
        return_code: int,
        stdout: OutputReader,
        stderr: OutputReader,
    ) -> pd.DataFrame:
        stdout_text = "\n".join(stdout.lines).strip()
        stderr_text = "\n".join(stderr.lines).strip()
        if return_code != 0:
            error_output = stderr_text or stdout_text or f"exit code {return_code}"
            error_output = f"{error_output}\nFull worker output: {self.worker_log_path}"
            if return_code < 0:
                error_output = f"{_signal_reason(-return_code)}\nLast output from the worker:\n{error_output}"
            log.error("Generator process failed for %s: %s", self.generator_config.name, error_output)
            raise GeneratorProcessError(error_output, return_code)

        self._reemit_worker_logs(stderr.marked)
        return await asyncio.to_thread(pd.read_parquet, output_path)

    def _reemit_worker_logs(self, marked: list[str]) -> None:
        """Replay a worker's own warnings into the shared orchestrator log."""
        for line in marked:
            payload = line[len(WORKER_LOG_PREFIX) :].strip()
            try:
                fields = json.loads(payload)
            except json.JSONDecodeError:  # Still show truncated/mangled outputs
                log.warning("[%s] %s", self.generator_config.name, payload)
                continue
            level = fields.get("levelno", 0)
            if level < logging.WARNING or not log.isEnabledFor(level):
                continue
            record = logging.makeLogRecord(fields)
            record.msg = f"[{self.generator_config.name}] {record.msg}"
            log.handle(record)

    def _write_profile(
        self,
        profile: RunProfile,
        scratch_dir: Path,
        spawned_at: float | None,
        status: str,
        *,
        return_code: int | None = None,
        error: str | None = None,
        outcome: str | None = None,
    ) -> None:
        """Save the timings of a generation run, after a successful or failed run."""
        profile.status = status
        profile.outcome = outcome
        profile.return_code = return_code
        profile.error = error
        if spawned_at is not None:
            # Approximate timings since a killed worker cannot report how long it ran
            profile.phases.setdefault("process", round(time.time() - spawned_at, 3))
        worker_timings = WorkerTimings.read(scratch_dir / WORKER_TIMINGS_NAME)
        if worker_timings is not None:
            profile.merge_worker(worker_timings, spawned_at=spawned_at)
        profile.write(self.profile_path)

    async def run_generator_process(
        self,
        data: pd.DataFrame,
        *,
        bounds: dict[str, dict[str, object]] | None = None,
        domain: dict[str, int] | None = None,
    ) -> pd.DataFrame:
        """Run one generator in a separate process, starting it again after a timeout or a kill."""
        with TemporaryDirectory(prefix="privacypark-generator-") as temp_dir:
            scratch_dir = Path(temp_dir)
            params_path, output_path, seed = await self._write_input(data, scratch_dir, bounds=bounds, domain=domain)
            log.info("[%s] Effective seed: %s", self.run_id, seed)
            command = self._build_worker_command(params_path=params_path)
            env = self._worker_environment(seed, scratch=self.shared_scratch or scratch_dir)

            name = self.generator_config.name
            run_id = self.run_id
            gpu_count = float(self.provider_config.num_gpus)
            cpu_count = float(self.provider_config.num_cpus)
            profile = RunProfile(
                run_id=run_id,
                generator=name or self.generator_config.model,
                model=self.generator_config.model,
                repetition=self.rep,
                sample=self.sample_df_path.stem,
                seed=seed,
                pixi_env=self.provider_config.env_for(has_gpus=self.resource_pool.has_gpus),
                num_gpus=gpu_count,
                num_cpus=cpu_count,
            )
            self.resource_pool.monitor.register_process(
                run_id=run_id,
                generator_name=name or self.generator_config.model,
                repetition=self.rep,
                sample_name=self.sample_df_path.stem,
            )
            log.debug("[%s] Waiting for resources (gpus=%g, cpus=%g)", name, gpu_count, cpu_count)
            try:
                queued = time.perf_counter()
                async with self.resource_pool.acquire(
                    num_gpus=gpu_count,
                    num_cpus=cpu_count,
                    run_id=run_id,
                ) as gpu_id:
                    queue_wait = round(time.perf_counter() - queued, 3)
                    if gpu_id is not None:
                        env["CUDA_VISIBLE_DEVICES"] = self.resource_pool.cuda_visible_device(gpu_id)
                    else:
                        env["CUDA_VISIBLE_DEVICES"] = ""  # Reserved no GPU, so no CUDA devices for this worker
                    profile.phases["queue_wait"] = queue_wait
                    profile.gpu_id = gpu_id
                    profile.cuda_visible_devices = env.get("CUDA_VISIBLE_DEVICES")
                    profile.threads = int(threads) if (threads := env.get("OMP_NUM_THREADS")) else None
                    for attempt in range(1, self.attempts + 1):
                        if attempt > 1:
                            profile = replace(
                                profile,
                                status="running",
                                outcome=None,
                                attempt=attempt,
                                process_id=None,
                                return_code=None,
                                error=None,
                                max_rss_mb=None,
                                phases={"queue_wait": queue_wait},
                                metadata={},
                            )
                        try:
                            result = await self._run_attempt(
                                profile,
                                command=command,
                                env=env,
                                gpu_id=gpu_id,
                                scratch_dir=scratch_dir,
                                output_path=output_path,
                            )
                            break
                        except GeneratorProcessError as exc:
                            if attempt >= self.attempts or not exc.transient:
                                raise
                            outcome = exc.outcome
                        delay = RETRY_DELAY * random.uniform(0.5, 1.5)  # noqa: S311 -- jitter, not security
                        log.warning(
                            "[%s] Attempt %d/%d ended with outcome '%s'; starting again in %.0fs",
                            run_id,
                            attempt,
                            self.attempts,
                            outcome,
                            delay,
                        )
                        self.resource_pool.monitor.mark_process_restarting(run_id=run_id, attempt=attempt + 1)
                        for stale in (output_path, scratch_dir / WORKER_TIMINGS_NAME):
                            stale.unlink(missing_ok=True)
                        await asyncio.sleep(delay)
            except BaseException as exc:
                if isinstance(exc, asyncio.CancelledError):
                    status = outcome = error = "cancelled"
                else:
                    status, outcome, error = "failed", getattr(exc, "outcome", "error"), str(exc)[:500]
                return_code = getattr(exc, "return_code", None)
                self.resource_pool.monitor.mark_process_failed(run_id=run_id, error=error, return_code=return_code)
                self._write_profile(
                    profile, scratch_dir, None, status, return_code=return_code, error=error, outcome=outcome
                )
                raise

            self.resource_pool.monitor.mark_process_finished(run_id=run_id, return_code=0)
            return result

    async def _run_attempt(
        self,
        profile: RunProfile,
        *,
        command: list[str],
        env: dict[str, str],
        gpu_id: int | None,
        scratch_dir: Path,
        output_path: Path,
    ) -> pd.DataFrame:
        """Start the worker once and return its output."""
        spawned_at = time.time()
        try:
            process = await self._start_process(command, env, gpu_id, cwd=scratch_dir)
            profile.process_id = process.pid
            return_code, stdout, stderr = await self._run_until_timeout(process)
            profile.phases["process"] = round(time.time() - spawned_at, 3)
            log.debug(
                "[%s] Process finished (id=%s, return code=%s)", self.generator_config.name, process.pid, return_code
            )
            result = await self._load_result(output_path, return_code, stdout, stderr)
        except BaseException as exc:
            if isinstance(exc, asyncio.CancelledError):
                status = outcome = error = "cancelled"
            else:
                status, outcome, error = "failed", getattr(exc, "outcome", "error"), str(exc)[:500]
            return_code = getattr(exc, "return_code", None)
            self._write_profile(
                profile, scratch_dir, spawned_at, status, return_code=return_code, error=error, outcome=outcome
            )
            raise
        self._write_profile(profile, scratch_dir, spawned_at, "succeeded", return_code=return_code, outcome="success")
        return result

    @checkpoint(relative_path="{self.sample_df_path.stem}.encoded.parquet")
    async def generate_from_encoded_data(self, encoded_data: pd.DataFrame, preprocessor: object) -> pd.DataFrame:
        """Run the generator on encoded data in a separate process."""
        bounds = domain = None
        if self.provider_config.needs_bounds:
            bounds = get_bounds_from_preprocessor(encoded_data, preprocessor)
            log.info("[%s] Using bounds from the preprocessor: %s", self.run_id, bounds)
        if self.provider_config.needs_domain:
            domain = get_domain_from_preprocessor(preprocessor)
            log.info("[%s] Using domain from the preprocessor: %s", self.run_id, domain)

        return await self.run_generator_process(encoded_data, bounds=bounds, domain=domain)

    @checkpoint(relative_path="{self.sample_df_path.stem}.synthetic.csv", no_reload=True)
    async def run(self) -> pd.DataFrame:
        """Run the complete synthetic data generation pipeline."""
        domain = DomainConfig.from_json_string(self.domain_path.read_text())
        # Off-thread so many queued runs don't block the event loop (and cancellation) at startup
        sample_df = await asyncio.to_thread(pd.read_csv, self.sample_df_path)

        encoded_data, preprocessor = await asyncio.to_thread(
            transform_data,
            sample_df,
            domain,
            self.provider_config.nominal_encoder,
            self.provider_config.continuous_encoder,
        )
        if self.synth_count == 0:
            log.info("[%s] synth_count is 0, so no generator is started", self.run_id)
            generated_data = pd.DataFrame(columns=list(preprocessor.get_feature_names_out()))
        else:
            generated_data = await self.generate_from_encoded_data(encoded_data, preprocessor)
        result, failed_columns = restore_dtypes(inverse_transform_data(generated_data, preprocessor), sample_df.dtypes)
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

        module = cfg.modules.generation
        assert module is not None

        self.reps = module.reps
        self.synth_count = module.synth_count
        self.output_path = Path(module.output_path)
        num_cpus = cfg.settings.num_cpus if cfg.settings.num_cpus is not None else max(1, os.cpu_count() or 1)
        num_gpus = cfg.settings.num_gpus if cfg.settings.num_gpus is not None else available_gpu_count()
        monitor = ui.monitor if ui is not None else None
        self.resource_pool = ResourcePool(num_gpus=num_gpus, num_cpus=num_cpus, monitor=monitor)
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
                generator_config=generator_config,
                rep=rep,
                synth_count=self.synth_count,
                output_path=rep_folder / f"model={generator_config.name}",
                resource_pool=self.resource_pool,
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
