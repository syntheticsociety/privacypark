# Generate your first synthetic dataset
_This tutorial has been generated using GPT-6.2 and verified by Jorrit_

We’ll use PrivacyPark to generate six fictional clinic visits from a four-row CSV and inspect the generated visits.

Follow the [installation instructions](guide_installation.md), then run the commands below from the root of the PrivacyPark repository in the same terminal.

## Create the input CSV

Make a fresh directory for this walkthrough and write four fictional clinic visits into it.

```bash
mkdir -p workspace
tutorial_dir=$(mktemp -d workspace/generation-tutorial.XXXXXXXX)
cat > "$tutorial_dir/visits.csv" <<'CSV'
visit_reason,age_years
asthma follow-up,47
asthma follow-up,68
blood pressure review,59
blood pressure review,73
CSV
cat "$tutorial_dir/visits.csv"
```

The terminal shows the header and the four visits you just wrote. Notice which ages appear with each visit reason.

## Describe the columns

Create the domain file. `visit_reason` is a category label, so we’ll mark it as `nominal`. `age_years` is numeric, so we’ll mark it as `continuous` in PrivacyPark’s domain file. Write the ages as whole numbers in the CSV, as shown above.

```bash
cat > "$tutorial_dir/visits-domain.json" <<'JSON'
{
  "features": {
    "visit_reason": "nominal",
    "age_years": "continuous"
  }
}
JSON
ls "$tutorial_dir"
```

You should see `visits-domain.json` and `visits.csv`. The two names under `features` match the CSV header.

## Generate six visits

Create a workflow that uses all four input rows and runs the built-in independent histograms generator once on CPU. We’ll call this generator `independent`.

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
  independent:
    model: builtin:indhist

modules:
  generation:
    reps: 1
    sample_count: null
    synth_count: 6
    output_path: ${workdir:}/generation-6
YAML

pixi run --frozen privacypark "$tutorial_dir/workflow.yaml" --no-rich-ui
```

When the command finishes, open the generated CSV.

```bash
cat "$tutorial_dir/generation-6/rep=0/model=independent/visits.sample.synthetic.csv"
```

You should see six rows below the header.

```csv
visit_reason,age_years
asthma follow-up,73
asthma follow-up,47
blood pressure review,68
blood pressure review,73
asthma follow-up,59
asthma follow-up,73
```

Look at the first visit. The generator paired an asthma follow-up with age 73 by sampling `visit_reason` and `age_years` independently. That combination is absent from the source, and the ages in the generated CSV are still whole numbers.
