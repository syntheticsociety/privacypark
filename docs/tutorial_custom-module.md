# Report exact row matches with a custom module

We’ll run PrivacyPark’s generation module, inspect the files it writes, and add a module that checks each synthetic CSV against its original dataset. By the end, the workflow will print which files contain exact row matches and how many matching rows each one contains.

Follow the [installation instructions](guide_installation.md) and run the commands from the repository root in the same terminal. We’ll use the fictional clinic visits from [Generate your first synthetic dataset](tutorial_synthetic-data.md).

## Run generation on four clinic visits

Create a fresh workspace for the clinic visits. In the printed CSV, notice the two ages associated with each visit reason.

```bash
mkdir -p workspace
tutorial_dir=$(mktemp -d workspace/custom-module-tutorial.XXXXXXXX)

cat > "$tutorial_dir/visits.csv" <<'CSV'
visit_reason,age_years
asthma follow-up,47
asthma follow-up,68
blood pressure review,59
blood pressure review,73
CSV

cat > "$tutorial_dir/visits-domain.json" <<'JSON'
{
  "features": {
    "visit_reason": "nominal",
    "age_years": "continuous"
  }
}
JSON

cat "$tutorial_dir/visits.csv"
```

The JSON file describes `visit_reason` as `nominal` and the numeric `age_years` as `continuous`. Configure one repetition with two generators. `first-rows` takes the first two rows, and `independent` samples the visit reason and age separately.

```bash
cat > "$tutorial_dir/workflow.yaml" <<'YAML'
settings:
  num_cpus: 1
  num_gpus: 0
  seed: 2
  modules:
    - modules.generation

dataset:
  filename: ${workdir:}/visits.csv
  domain: ${workdir:}/visits-domain.json

generators:
  first-rows:
    model: builtin:head
  independent:
    model: builtin:indhist

modules:
  generation:
    reps: 1
    sample_count: null
    synth_count: 2
    output_path: ${workdir:}/generation
YAML

pixi run --frozen privacypark "$tutorial_dir/workflow.yaml" --no-rich-ui
```

## Inspect what generation wrote

Open the sample that the generation module prepared in `rep=0`, the first repetition.

```bash
generation_dir="$tutorial_dir/generation"
cat "$generation_dir/rep=0/visits.sample.csv"
```

You should see all four original visits. With `sample_count: null`, generation links the sample to the input CSV. Both generators receive that same sample, and `synth_count: 2` requests two rows from each. Open the two output files.

```bash
cat "$generation_dir/rep=0/model=first-rows/visits.sample.synthetic.csv"
cat "$generation_dir/rep=0/model=independent/visits.sample.synthetic.csv"
```

The first file contains asthma follow-ups at ages 47 and 68. The second contains an asthma follow-up at age 73 and a blood pressure review at age 47. Compare each pair with the original visits. Both rows in the first file match, and the two combinations in the second file are absent from the source.

Notice the path `rep=0/model=independent/visits.sample.synthetic.csv`. The generation settings give us the output directory and repetition count. The keys under `generators` give us the model folder names. The original filename `visits.csv` gives us the `visits` stem. We’ll use those same pieces to find every synthetic CSV from the workflow.

## Write the reporting module

Create `privacypark/modules/tutorial_exact_matches.py` with the following code. The module builds a set of original rows, then counts each synthetic row that appears in that set. `DictReader` lets us compare the CSV fields as text by column name, even if the columns appear in a different order. In this example, the source and generated CSVs both write ages as whole numbers such as `47`.

```python
import asyncio
import csv
from pathlib import Path

from privacypark.datatypes import WorkflowConfig


def read_rows(path: Path) -> tuple[list[str], list[tuple[str, ...]]]:
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        columns = sorted(reader.fieldnames or [])
        if not columns:
            raise ValueError(f"Missing CSV header in {path}")
        rows = [tuple(row[column] for column in columns) for row in reader]
    return columns, rows


def report_exact_matches(cfg: WorkflowConfig) -> None:
    generation = cfg.modules.generation
    if generation is None:
        raise ValueError("Configure modules.generation before running the report")

    output_dir = Path(generation.output_path)
    files_checked = 0
    files_with_matches = 0

    for source_path in cfg.dataset.filename:
        source_columns, source_rows = read_rows(source_path)
        original_rows = set(source_rows)

        for repetition in range(generation.reps):
            for name in cfg.generators:
                relative_path = (
                    Path(f"rep={repetition}") / f"model={name}" / f"{source_path.stem}.sample.synthetic.csv"
                )
                synthetic_columns, synthetic_rows = read_rows(output_dir / relative_path)
                if synthetic_columns != source_columns:
                    raise ValueError(f"Columns in {relative_path} differ from {source_path}")

                matches = sum(row in original_rows for row in synthetic_rows)
                files_checked += 1
                files_with_matches += int(matches > 0)
                print(f"{relative_path}: {matches}/{len(synthetic_rows)} rows match")

    print(f"Synthetic files with exact matches: {files_with_matches}/{files_checked}")


async def run(cfg: WorkflowConfig, ui) -> None:
    await asyncio.to_thread(report_exact_matches, cfg)
```

PrivacyPark calls the module’s `async def run(cfg, ui)` entry point. `cfg` is the same workflow configuration that generation used. `cfg.dataset.filename` points to the full original CSVs, so the report still checks the full source when generation uses a smaller sample. The report prints to the terminal when we run with `--no-rich-ui`.

## Run the report after generation

In `workflow.yaml`, add `modules.tutorial_exact_matches` immediately after `modules.generation` in the list under `settings`. PrivacyPark runs these entries in order, so the report can open the files generation produced.

```yaml
  modules:
    - modules.generation
    - modules.tutorial_exact_matches
```

Save the workflow and rerun it. Generation reuses the completed CSVs from the first run.

```bash
pixi run --frozen privacypark "$tutorial_dir/workflow.yaml" --no-rich-ui
```

The report should end with these lines.

```text
rep=0/model=first-rows/visits.sample.synthetic.csv: 2/2 rows match
rep=0/model=independent/visits.sample.synthetic.csv: 0/2 rows match
Synthetic files with exact matches: 1/2
```

An exact match means both the visit reason and age agree with the same original row. The report counts each matching synthetic row. An independently generated row can also match by chance.
