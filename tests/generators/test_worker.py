import json
import os
import subprocess
import sys

from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from privacypark.generators import worker


def test_worker_loads_configuration_from_file(tmp_path: Path, monkeypatch, mocker) -> None:
    params = {
        "model": "test:example",
        "input": str(tmp_path / "input.parquet"),
        "output": str(tmp_path / "output.parquet"),
        "seed": 42,
        "strict": True,
        "count": 2,
        "model_params": {"model": "value"},
        "fit_params": {"fit": "value"},
        "gen_params": {"gen": "value"},
        "bounds": {"x": {"min": 0, "max": 1}},
    }
    params_path = tmp_path / "params.json"
    params_path.write_text(json.dumps(params))
    input_data = pd.DataFrame({"x": [1, 2]})
    generated = pd.DataFrame({"x": [3, 4]})
    calls = {}

    class TestActor:
        def __init__(self, model_name, **kwargs) -> None:
            calls["init"] = (model_name, kwargs)

        def _load_models(self):
            calls["load_models"] = True
            return {}

        def set_bounds(self, bounds) -> None:
            calls["bounds"] = bounds

        def fit_and_generate(self, data, **kwargs):
            calls["generate"] = (data, kwargs)
            return generated

    monkeypatch.setattr(
        worker.GeneratorRegistry,
        "resolve_provider",
        lambda _model: (SimpleNamespace(actor=TestActor), "example"),
    )
    monkeypatch.setattr(worker.utils.random, "RANDOM_SEED", None)
    monkeypatch.setattr(worker.utils.random, "STRICT_DETERMINISM", False)
    read_parquet = mocker.patch.object(worker.pd, "read_parquet", return_value=input_data)
    ensure_numpy_dtypes = mocker.patch.object(worker, "ensure_numpy_dtypes", return_value=input_data)
    to_parquet = mocker.patch.object(pd.DataFrame, "to_parquet")
    seed_random = mocker.patch.object(worker, "seed_random")

    worker.main(params_path)

    read_parquet.assert_called_once_with(params["input"])
    ensure_numpy_dtypes.assert_called_once_with(input_data)
    seed_random.assert_called_once_with(42, strict=True)
    assert worker.utils.random.RANDOM_SEED == 42
    assert worker.utils.random.STRICT_DETERMINISM is True
    assert calls["init"] == (
        "example",
        {
            "model_params": params["model_params"],
            "fit_params": params["fit_params"],
            "gen_params": params["gen_params"],
            "seed": 42,
        },
    )
    assert calls["bounds"] == params["bounds"]
    assert calls["load_models"], "the worker must trigger the model imports so they are timed apart from the fit"
    generated_data, generate_kwargs = calls["generate"]
    pd.testing.assert_frame_equal(generated_data, input_data)
    assert generate_kwargs == {"count": 2, "_random_seed": 42}
    to_parquet.assert_called_once_with(params["output"], index=False)
    timings = json.loads((tmp_path / "timings.json").read_text())
    assert timings["phases"]["import"] >= 0
    assert timings["max_rss_mb"] > 0


def test_importing_worker_does_not_import_orchestration() -> None:
    code = (
        "import sys, privacypark.generators.worker\n"
        "assert 'privacypark.generators.flow' not in sys.modules\n"
        "assert 'privacypark.generators.worker_runner' not in sys.modules\n"
    )

    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603  # trusted interpreter and source


# The worker starts once per generation in a provider environment, where importing
# scikit-learn costs about as much as everything else put together. It only needs
# ensure_numpy_dtypes, so the encoders must stay out of its import graph.
WORKER_FORBIDDEN_IMPORTS = ("sklearn", "scipy", "privacypark.generators.preprocessing")


def test_importing_worker_does_not_import_encoders() -> None:
    code = (
        "import sys, privacypark.generators.worker\n"
        f"forbidden = sorted(m for m in {WORKER_FORBIDDEN_IMPORTS!r} if m in sys.modules)\n"
        "assert not forbidden, forbidden\n"
    )

    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603  # trusted interpreter and source


def test_column_helpers_stay_free_of_encoders() -> None:
    """Actors import privacypark.generators.columns directly; it must not drag scikit-learn in."""
    code = (
        "import sys, privacypark.generators.columns\n"
        "forbidden = sorted(m for m in ('sklearn', 'scipy') if m in sys.modules)\n"
        "assert not forbidden, forbidden\n"
    )

    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603  # trusted interpreter and source


def test_worker_exits_when_the_orchestrator_dies() -> None:
    parent = subprocess.Popen(["sleep", "30"])  # noqa: S607  # stands in for the orchestrator
    code = (
        "from privacypark.generators import worker\n"
        "import time\n"
        "worker._exit_with_parent(interval=0.05)\n"
        "time.sleep(10)\n"
    )
    env = {**os.environ, worker.PARENT_PID_ENV: str(parent.pid)}
    child = subprocess.Popen([sys.executable, "-c", code], env=env)  # noqa: S603  # trusted interpreter and source

    parent.kill()
    parent.wait()

    assert child.wait(timeout=5) == 1
