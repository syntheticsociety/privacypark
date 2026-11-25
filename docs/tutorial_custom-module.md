# Report exact row matches with a custom module

We’ll run PrivacyPark’s generation module, inspect the files it writes, and add a module that checks each synthetic CSV against its original dataset. By the end, the workflow will print which files contain exact row matches and how many matching rows each one contains.

Follow the [installation instructions](guide_installation.md) and run the commands from the repository root in the same terminal. We’ll use the fictional café orders from [Generate your first synthetic dataset](tutorial_synthetic-data.md).

## Run generation on four café orders

Create a fresh workspace with two columns of labels. In the printed CSV, notice that every coffee is large and every tea is small.

```bash
mkdir -p workspace
tutorial_dir=$(mktemp -d workspace/custom-module-tutorial.XXXXXXXX)

cat > "$tutorial_dir/orders.csv" <<'CSV'
drink,size
tea,small
tea,small
coffee,large
coffee,large
CSV

cat > "$tutorial_dir/orders-domain.json" <<'JSON'
{
  "features": {
    "drink": "nominal",
    "size": "nominal"
  }
}
JSON

cat "$tutorial_dir/orders.csv"
```

The JSON file tells generation to treat both columns as labels. Configure one repetition with two generators. `first-rows` takes the first two rows, and `cafe` samples the drink and size columns independently.

```bash
cat > "$tutorial_dir/workflow.yaml" <<'YAML'
settings:
  num_cpus: 1
  num_gpus: 0
  seed: 42
  modules:
    - modules.generation

dataset:
  filename: ${workdir:}/orders.csv
  domain: ${workdir:}/orders-domain.json

generators:
  first-rows:
    model: builtin:head
  cafe:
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
cat "$generation_dir/rep=0/orders.sample.csv"
```

You should see all four original orders. With `sample_count: null`, generation links the sample to the input CSV. Both generators receive that same sample, and `synth_count: 2` requests two rows from each. Open the two output files.

```bash
cat "$generation_dir/rep=0/model=first-rows/orders.sample.synthetic.csv"
cat "$generation_dir/rep=0/model=cafe/orders.sample.synthetic.csv"
```

The first file contains two small teas. The second contains a small coffee and a large tea. Compare each drink and size pair with the original orders. The two small teas match, and the two new combinations are absent from the original.

Notice the path `rep=0/model=cafe/orders.sample.synthetic.csv`. The generation settings give us the output directory and repetition count. The keys under `generators` give us the model folder names. The original filename `orders.csv` gives us the `orders` stem. We’ll use those same pieces to find every synthetic CSV from the workflow.

## Write the reporting module

Create `privacypark/modules/tutorial_exact_matches.py` with the following code. The module builds a set of original rows, then counts each synthetic row that appears in that set. `DictReader` lets us compare the field values by column name, even if the columns appear in a different order.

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
rep=0/model=first-rows/orders.sample.synthetic.csv: 2/2 rows match
rep=0/model=cafe/orders.sample.synthetic.csv: 0/2 rows match
Synthetic files with exact matches: 1/2
```

Each occurrence of a matching synthetic row counts, which is why the two small teas contribute two matches. An exact match tells you that every field agrees with an original row. An independently generated row can also match by chance.
