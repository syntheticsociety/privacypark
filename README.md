# privacypark

## Installation (development)


To install privacypark, clone the repository and install the dependencies using [pixi](https://pixi.sh/latest/) (using Python 3.10):


```bash
git clone https://github.com/synthetic-society/privacypark.git
cd privacypark
pixi install
```

> [!NOTE]
> pixi will automatically create separate environments for two packages (sdv and synthcity) that have incompatible dependencies. The environments are called: env-sdv and env-synthcity, and must be specificied in the workflow file below.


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
  # Built-in resampling generator
  nonprivate:
    model: builtin:resample
    gen_params:
      replace: true

  # Gaussian copula and CTGAN from SDV
  sdv-copula:
    model: sdv:GaussianCopulaSynthesizer
    runtime_env: {"pixi": {"env": "env-sdv"}}
  sdv-ctgan:
    model: sdv:CTGANSynthesizer
    runtime_env: {"pixi": {"env": "env-sdv"}}

  # PrivBayes from SynthCity
  synthcity-privbayes:
    model: synthcity:privbayes
    runtime_env: {"pixi": {"env": "env-synthcity"}}

modules:
  evaluation:
    reps: 1  # number of repetitions
    symlink_orig: false  # symlink the original sample dataset in each synthetic folder (false to copy)
    orig_count: 1000  # number of samples to use from the original dataset (null to use all)
    synth_count: 1000  # number of samples to generate (null to use the same as the original dataset)
    output_path: ${workdir:}/evaluation/
```

## Run the workflow

```bash
pixi run python -m privacypark -c example-workflow/workflow.yaml
```


