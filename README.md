# privacypark

## Installation


To install privacypark, clone the repository and install the dependencies using Poetry (using Python 3.10):


```bash
git clone https://github.com/synthetic-society/privacypark.git
cd privacypark
```

1. Create a new conda environment for PrivacyPark:
    ```bash
    conda create --name privacypark python=3.10
    ```

2. Activate the environment and install dependencies using Poetry:
    ```bash
    conda activate privacypark
    poetry install

    ```

## Installation of optional environment for synthcity

If you want to use the synthcity generator, you can install it in a separate conda environment and reference it in the workflow configuration file.

1. Create a new conda environment for SynthCity:
    ```bash
    conda create --name env-synthcity python=3.10
    ```

2. Activate the environment:
    ```bash
    conda activate env-synthcity
    ```

3. Install SynthCity using pip:
    ```bash
    pip install synthcity==0.2.10 ray==2.24.0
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
  # Built-in resampling generator
  nonprivate:
    model: builtin:resample
    gen_params:
      replace: true

  # Gaussian copula and CTGAN from SDV
  sdv-copula:
    model: sdv:GaussianCopulaSynthesizer
  sdv-ctgan:
    model: sdv:CTGANSynthesizer

  # PrivBayes from SynthCity
  synthcity-privbayes:
    model: synthcity:privbayes
    runtime_env:
      conda: env-synthcity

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
poetry run python -m privacypark -c example-workflow/workflow.yaml
```


