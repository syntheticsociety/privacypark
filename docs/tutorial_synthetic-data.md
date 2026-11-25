# Generate your first synthetic dataset
_This tutorial has been generated using GPT-6.2 and verified by Jorrit_

In this tutorial we will use PrivacyPark to generate six fictional café orders from a four-row CSV. After we adjust the configuration to generate an additional twelve fictional café orders. 

Follow the [installation instructions](installation.md), then run the commands below from the root of the PrivacyPark repository in the same terminal.

## Create the input CSV

Make a fresh directory for this walkthrough and write four fictional orders into it.

```bash
mkdir -p workspace
tutorial_dir=$(mktemp -d workspace/generation-tutorial.XXXXXXXX)
cat > "$tutorial_dir/orders.csv" <<'CSV'
drink,size
tea,small
tea,small
coffee,large
coffee,large
CSV
cat "$tutorial_dir/orders.csv"
```

The terminal shows the header and the four orders you just wrote. Notice that tea appears only in `small` and coffee only in `large`.

## Describe the columns

Create the domain file. Both columns contain labels, so we’ll mark them as `nominal`.

```bash
cat > "$tutorial_dir/orders-domain.json" <<'JSON'
{
  "features": {
    "drink": "nominal",
    "size": "nominal"
  }
}
JSON
ls "$tutorial_dir"
```

You should see `orders-domain.json` and `orders.csv`. The two names under `features` match the CSV header.

## Generate six orders

Create a workflow that uses all four input rows and runs the built-in independent histograms generator once on CPU. We’ll call this generator `cafe`.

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
  cafe:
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
cat "$tutorial_dir/generation-6/rep=0/model=cafe/orders.sample.synthetic.csv"
```

You should see six rows below the header.

```csv
drink,size
coffee,small
tea,small
tea,small
coffee,large
coffee,small
tea,large
```

Look at the first order. The input only had large coffees, but the generator can make a small coffee because it samples `drink` and `size` independently.
