# Generate your first synthetic dataset

We will create a fictional dataset of medical visits, use PrivacyPark to a synthetic dataset and inspect the synthetic dataset.

First, install PrivacyPark by following the [installation instructions](guide_installation.md). Then open a terminal and follow the instructions in this terminal.

## Create the input CSV

Create a fresh directory and place in it a csv file with four fictional medical visits.

```bash
mkdir -p workspace
tutorial_dir=$(mktemp -d workspace/generation-tutorial.XXX)
cat > "$tutorial_dir/visits.csv" <<'CSV'
visit_reason,age_years
asthma follow-up,47
asthma follow-up,68
blood pressure review,59
blood pressure review,73
CSV
```

Inspect the created dataset.

```bash
cat "$tutorial_dir/visits.csv"
```

The terminal shows the column names, and the four fictional medical visits. Notice that we have two different types of features: `visit_reason` is nominal and `age_years` is continuous. PrivacyPark does not infer feature-types, but rather requires us to describe the dataset.

## Describe the dataset

Create a domain file that describes the dataset. The domain file should at minimum define `features`; a mapping from the column name to the feature type. 

```bash
cat > "$tutorial_dir/visits-domain.json" <<'JSON'
{
  "features": {
    "visit_reason": "nominal",
    "age_years": "continuous"
  }
}
JSON
```

See the [domain file reference](reference_domain.md) for the full specification.

Now that we have created the domain file, we should see both `visits-domain.json` and `visits.csv` in our tutorial directory. Run `ls` to verify this.

```bash
ls "$tutorial_dir"
```

## Generate the synthetic data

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
  filename: ${config_dir:}/visits.csv
  domain: ${config_dir:}/visits-domain.json

generators:
  independent:
    model: builtin:indhist

modules:
  generation:
    reps: 1
    sample_count: null
    synth_count: 6
    output_path: ${config_dir:}/generation-6
YAML

```

Run PrivacyPark to generate the synthetic dataset. This should take a few seconds.

```bash
pixi run --frozen privacypark "$tutorial_dir/workflow.yaml" --no-rich-ui
```


When the command finishes, open the generated CSV.

```bash
cat "$tutorial_dir/generation-6/rep=0/model=independent/visits.sample.synthetic.csv"
```

You should see the following output.

```csv
visit_reason,age_years
asthma follow-up,73
asthma follow-up,47
blood pressure review,68
blood pressure review,73
asthma follow-up,59
asthma follow-up,73
```
