"""Execute generator workers, including subprocess cleanup and retries."""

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

from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import pandas as pd

from privacypark import utils
from privacypark.core.exceptions import PrivacyParkError
from privacypark.datatypes import Generator
from privacypark.generators.columns import ensure_parquet_dtypes
from privacypark.generators.profiling import WORKER_TIMINGS_NAME, RunOutcome, RunProfile, WorkerTimings
from privacypark.generators.registry import ProviderConfig
from privacypark.generators.worker import PARENT_PID_ENV, WORKER_LOG_PREFIX, WorkerParams
from privacypark.ui.runtime import INACTIVE_MONITOR, InactiveMonitor, RuntimeMonitor
from privacypark.utils.pixi import pixi_command
from privacypark.utils.resources import ResourcePool
from privacypark.utils.stream_pipe import OutputReader


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


log = logging.getLogger(__name__)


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


class AttemptsExhaustedError(PrivacyParkError, RuntimeError):
    """The persisted worker attempt budget has been spent."""


#: Seconds to wait before a retry, with jitter, so workers that peaked together don't do so again
RETRY_DELAY = 30.0


_FRAMEWORK_ENV_PREFIXES = ("XLA_", "TF_", "OMP_", "MKL_", "CUDA_")
_THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
)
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


def _classify_failure(exc: BaseException) -> RunOutcome:
    if isinstance(exc, asyncio.CancelledError):
        return RunOutcome("cancelled", "cancelled", error="cancelled")
    return RunOutcome(
        "failed",
        getattr(exc, "outcome", "error"),
        getattr(exc, "return_code", None),
        str(exc) if isinstance(exc, GeneratorProcessError) else f"{type(exc).__name__}: {exc}",
    )


@dataclass(kw_only=True)
class WorkerRunner:
    """Execute encoded data using explicit run metadata and a resolved provider."""

    run_id: str
    generator_config: Generator
    provider_config: ProviderConfig
    rep: int
    sample_name: str
    synth_count: int | None
    worker_log_path: Path
    profile_path: Path
    resource_pool: ResourcePool
    seed: int | None
    monitor: RuntimeMonitor | InactiveMonitor = INACTIVE_MONITOR
    timeout: int | None = None
    attempts: int = 1
    shared_scratch: Path | None = None
    _held: RunProfile | None = field(default=None, init=False, repr=False)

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

        seed = self.seed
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
        # Limit CPU and threads for joblib and various numerical libraries.
        threads = str(max(1, int(self.provider_config.num_cpus)))
        for variable in _THREAD_VARIABLES:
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
        return await asyncio.create_subprocess_exec(
            *command,
            cwd=cwd,
            env=env,
            stdin=asyncio.subprocess.DEVNULL,  # ensure a worker doesn't hang on a prompt (e.g. license to accept)
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            # Start a group so cancellation also stops pixi and its child process.
            start_new_session=True,
        )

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
            if return_code < 0:
                raise GeneratorProcessError(_signal_reason(-return_code), return_code)
            timings = WorkerTimings.read(output_path.with_name(WORKER_TIMINGS_NAME))
            if timings is not None and timings.error is not None:
                raise GeneratorProcessError(timings.error, return_code)
            raise GeneratorProcessError(
                f"The generator process exited with code {return_code} without any Python exception. "
                f"See the worker log: {self.worker_log_path}",
                return_code,
            )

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

    @property
    def active_profile(self) -> RunProfile:
        """Current profile, including its latest retry attempt."""
        assert self._held is not None
        return self._held

    @asynccontextmanager
    async def reserve(self) -> AsyncIterator[None]:
        """Reserve resources before preparing data and hold them while running/retrying."""
        profile = RunProfile(
            run_id=self.run_id,
            generator=self.generator_config.name or self.generator_config.model,
            model=self.generator_config.model,
            repetition=self.rep,
            sample=self.sample_name,
            seed=self.seed,
            pixi_env=self.provider_config.env_for(has_gpus=self.resource_pool.has_gpus),
            num_gpus=float(self.provider_config.num_gpus),
            num_cpus=float(self.provider_config.num_cpus),
            worker_log=str(self.worker_log_path),
        )
        self.monitor.register_process(
            run_id=self.run_id, generator_name=profile.generator, repetition=self.rep, sample_name=self.sample_name
        )
        log.debug(
            "[%s] Waiting for resources (gpus=%g, cpus=%g)", profile.generator, profile.num_gpus, profile.num_cpus
        )
        try:
            queued = time.perf_counter()
            async with self.resource_pool.acquire(
                num_gpus=profile.num_gpus, num_cpus=profile.num_cpus, run_id=self.run_id
            ) as gpu_id:
                self.monitor.mark_resources_ready(run_id=self.run_id)
                profile.phases["queue_wait"] = round(time.perf_counter() - queued, 3)
                profile.gpu_id = gpu_id
                self._held = profile
                yield
        except BaseException as exc:
            profile = self._held or profile
            failure = _classify_failure(exc)
            assert failure.error is not None
            if profile.status in {"running", "succeeded"} and not isinstance(exc, AttemptsExhaustedError):
                profile.finish(self.profile_path, None, None, failure)
            self.monitor.mark_process_failed(run_id=self.run_id, error=failure.error, return_code=failure.return_code)
            raise
        else:
            profile = self._held or profile
            if profile.status == "running":
                profile.finish(self.profile_path, None, None, RunOutcome("succeeded", "success", return_code=0))
            self.monitor.mark_process_finished(run_id=self.run_id, return_code=0)
        finally:
            self._held = None

    async def run_generator_process(
        self,
        data: pd.DataFrame,
        *,
        bounds: dict[str, dict[str, object]] | None = None,
        domain: dict[str, int] | None = None,
    ) -> pd.DataFrame:
        """Run the worker on encoded data, waiting for resources unless ``reserve`` already holds them."""
        if self._held is None:
            async with self.reserve():
                return await self._run_worker(data, bounds=bounds, domain=domain)
        return await self._run_worker(data, bounds=bounds, domain=domain)

    async def _run_worker(
        self,
        data: pd.DataFrame,
        *,
        bounds: dict[str, dict[str, object]] | None,
        domain: dict[str, int] | None,
    ) -> pd.DataFrame:
        """Write the worker's input and run it, keeping the held resources across all execution attempts."""
        profile = self._held
        assert profile is not None
        first_attempt = self._next_attempt()
        with TemporaryDirectory(prefix="privacypark-generator-") as temp_dir:
            scratch_dir = Path(temp_dir)
            params_path, output_path, seed = await self._write_input(data, scratch_dir, bounds=bounds, domain=domain)
            log.info("[%s] Effective seed: %s", self.run_id, seed)
            command = self._build_worker_command(params_path=params_path)
            env = self._worker_environment(seed, scratch=self.shared_scratch or scratch_dir)
            gpu_id = profile.gpu_id
            env["CUDA_VISIBLE_DEVICES"] = self.resource_pool.cuda_visible_device(gpu_id) if gpu_id is not None else ""
            profile.cuda_visible_devices = env["CUDA_VISIBLE_DEVICES"]
            profile.threads = int(threads) if (threads := env.get("OMP_NUM_THREADS")) else None
            return await self._run_with_retries(
                profile,
                first_attempt=first_attempt,
                command=command,
                env=env,
                gpu_id=gpu_id,
                scratch_dir=scratch_dir,
                output_path=output_path,
            )

    def _attempt_marker(self, attempt: int) -> Path:
        return self.profile_path.with_name(f"{self.sample_name}.attempt-{attempt}.chk")

    def _next_attempt(self) -> int:
        # Import completed failures from workflows predating the durable attempt markers.
        if not self._attempt_marker(1).exists() and self.profile_path.exists():
            previous = json.loads(self.profile_path.read_text(encoding="utf-8"))
            if previous.get("run_id") == self.run_id and previous.get("status") == "failed" and (
                previous.get("return_code") is not None or "process" in previous.get("phases", {})
            ):
                # Create marker 1 last so interrupted migrations can be repeated.
                for used in range(previous.get("attempt", 1), 0, -1):
                    self._attempt_marker(used).touch(exist_ok=True)

        for attempt in range(1, self.attempts + 1):
            if not self._attempt_marker(attempt).exists():
                return attempt
        raise AttemptsExhaustedError(f"[{self.run_id}] All {self.attempts} worker attempts have been used")

    async def _run_with_retries(
        self,
        profile: RunProfile,
        *,
        first_attempt: int,
        command: list[str],
        env: dict[str, str],
        gpu_id: int | None,
        scratch_dir: Path,
        output_path: Path,
    ) -> pd.DataFrame:
        """Run the worker, retrying if it fails."""
        delay = 0.0
        for attempt in range(first_attempt, self.attempts + 1):
            if attempt > 1:
                profile = profile.next_attempt(attempt)
                self._held = profile
            spawned_at = None
            outcome = RunOutcome("succeeded", "success", return_code=0)
            try:
                if attempt > 1:
                    self.monitor.mark_process_restarting(run_id=self.run_id, attempt=attempt)
                    for stale in (output_path, scratch_dir / WORKER_TIMINGS_NAME):
                        stale.unlink(missing_ok=True)
                    await asyncio.sleep(delay)
                try:
                    self._attempt_marker(attempt).touch(exist_ok=False)
                except FileExistsError as exc:
                    outcome = None  # The owner of this attempt writes its profile.
                    raise AttemptsExhaustedError(f"[{self.run_id}] Attempt {attempt} already claimed") from exc
                spawned_at = time.time()
                return await self._run_attempt(
                    profile, command=command, env=env, gpu_id=gpu_id, scratch_dir=scratch_dir, output_path=output_path
                )
            except AttemptsExhaustedError:
                raise
            except BaseException as exc:
                outcome = _classify_failure(exc)
                if not isinstance(exc, GeneratorProcessError) or attempt >= self.attempts or not exc.transient:
                    raise
                delay = RETRY_DELAY * random.uniform(0.5, 1.5)  # noqa: S311 -- jitter, not security
                log.warning(
                    "[%s] Attempt %d/%d ended with outcome '%s'; starting again in %.0fs",
                    self.run_id,
                    attempt,
                    self.attempts,
                    outcome.outcome,
                    delay,
                )
            finally:
                if outcome is not None:
                    profile.finish(self.profile_path, scratch_dir, spawned_at, outcome)
        raise AssertionError("Retry loop ended without a result")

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
        process = await self._start_process(command, env, gpu_id, cwd=scratch_dir)
        try:
            profile.process_id = process.pid
            self.monitor.mark_process_started(run_id=self.run_id, process_id=process.pid)
            return_code, stdout, stderr = await self._run_until_timeout(process)
            profile.phases["process"] = round(time.time() - spawned_at, 3)
            log.debug(
                "[%s] Process finished (id=%s, return code=%s)", self.generator_config.name, process.pid, return_code
            )
            return await self._load_result(output_path, return_code, stdout, stderr)
        finally:
            # Monitoring and output handling must not leave a live worker behind if they fail.
            await terminate_process(process)
