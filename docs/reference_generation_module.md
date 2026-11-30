# The generation module

The generation module is responsible for creating synthetic datasets. See [Generate your first synthetic dataset](tutorial_synthetic-data-generation.md) for a tutorial.

## Output Layout

`modules.generation` creates:

```text
generation/
  workflow.manifest.json
  df.domain.json
  rep=0/
    df.sample.csv
    df.sample.csv.json
    model=<generator-name>/
      df.sample.encoded.parquet
      df.sample.synthetic.csv
      df.sample.profile.json
```

Sample files are symlinked to the source dataset when `sample_count` is `null`; otherwise a CSV sample is written. Each run also writes a `*.profile.json` summary with status, outcome, timings, and
resource usage. Run `scripts/summarize_profiles.py` to combine these summaries.

A small manifest file is created in the output directory to record the configuration used for the run, to detect when the config has changed and prevent mixing results from different configurations. When the configuration changes, the CLI shows a diff and asks `Override the manifest and continue? [y/N]`. Pass `--force` to override the manifest and continue without prompting.
