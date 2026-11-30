import json
import subprocess
import sys
from pathlib import Path

import yaml


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "migrate_configs.py"


def migrate(directory, *flags, check=True):
    return subprocess.run([sys.executable, str(SCRIPT), str(directory), *flags], check=check,
                          text=True, capture_output=True)


def test_recursive_migration(tmp_path):
    sub = tmp_path / "nested"
    sub.mkdir()
    workflow = sub / "experiment.yml"
    original = """# batch configuration
settings: {num_cpus: 0, num_gpus: 2, log_dir: null}
generators:
  demo: {model: 'builtin:resample', num_gpus: 0.25, model_params: {num_gpus: 4}}
modules:
  generation:
    output_path: '${workdir:}/out' # keep this comment
"""
    workflow.write_text(original)
    domain = tmp_path / "visits.json"
    old = {"features": {"size": "ordinal", "site": "nominal"},
           "preprocessing": {"missing_ordinal_categories": "ignore", "missing_ordinal_categories_in_data": "error"}}
    domain.write_text(json.dumps(old))
    unrelated = sub / "service.yaml"
    unrelated.write_text("service: {output_path: old}\n")
    assert str(domain) in migrate(tmp_path, "--dry-run").stdout
    assert workflow.read_text() == original
    assert json.loads(domain.read_text()) == old
    migrate(tmp_path)
    new = yaml.safe_load(workflow.read_text())
    assert new["settings"] == {"num_cpus": 1, "num_gpus": 2, "log_dir": "./logs/"}
    assert new["modules"]["generation"] == {"output_dir": "${config_dir:}/out"}
    assert new["generators"]["demo"] == {"model": "builtin:resample", "model_params": {"num_gpus": 4}, "gpu_share": 0.25}
    assert "# keep this comment" in workflow.read_text()
    assert json.loads(domain.read_text())["preprocessing"] == {
        "ordinal": {"category_definition": "ignore", "unobserved_categories": "warn"},
        "nominal": {"category_definition": "error", "unobserved_categories": "warn"},
    }
    assert unrelated.read_text() == "service: {output_path: old}\n"
    assert migrate(tmp_path).stdout == ""


def test_reports_conflicts_without_partial_file_updates(tmp_path):
    domain = tmp_path / "domain.json"
    original = json.dumps({"features": {"a": "ordinal", "b": "ordinal"}, "features_categories": {"a": ["low"]},
                           "preprocessing": {"missing_ordinal_categories": "warn"}})
    domain.write_text(original)
    workflow = tmp_path / "workflow.yaml"
    config = "settings: {num_cpus: 0}\ngenerators: {a: {num_gpus: 2}}\n"
    workflow.write_text(config)
    result = migrate(tmp_path, check=False)
    assert result.returncode == 1
    assert str(domain) in result.stderr and str(workflow) in result.stderr
    assert workflow.read_text() == config
    assert domain.read_text() == original
