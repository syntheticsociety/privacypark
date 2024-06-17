# privacypark

## Installation

To install privacypark, clone the repository and install the dependencies using Poetry (using Python 3.10):


```bash
git clone https://github.com/synthetic-society/privacypark.git
cd privacypark
poetry install
```

## Example workflow (evaluation only)

Here's a quick example to start using privacypark:

- Create a new directory for your workflow.
- Add your data files and a configuration file (workflow.yaml) to this directory.
- Run the workflow


Folder structure:
```
example-workflow/
  workflow.yaml
  data/
    df.csv
    df-domain.json
```

Example workflow.yaml configuration:

```yaml
# Workdir: ${workdir:} points to the directory where the workflow config file is located

settings:
  nprocs: 2
  seed: 12345678
  modules:
    - modules.evaluation

dataset:
  filename: ${workdir:}/data/df.csv
  secret_attr: SECRET-ATTR
  secret_val: 1
  domain: ${workdir:}/data/df-domain.json

generators:
  nonprivate:
    model: builtin:resample
    gen_params:
      replace: true

modules:
  evaluation:
    reps: 1  # number of repetitions
    symlink_orig: true  # symlink the original sample dataset in each synthetic folder (false to copy)
    orig_count: null  # number of samples to use from the original dataset (null to use all)
    synth_count: null  # number of samples to generate (null to use the same as the original dataset)
    output_path: ${workdir:}/evaluation/
```

## Run the workflow

```bash
poetry run python -m privacypark -c example-workflow/workflow.yaml
```


