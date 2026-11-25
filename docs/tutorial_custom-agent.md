# Build a custom generator agent

We’ll add a generator agent to PrivacyPark and call it from a YAML workflow. The agent will create six fictional clinic visits by randomly copying whole rows from a four-row CSV. We’ll check the output for the same age and visit reason pairings as the source.

Follow the [installation instructions](guide_installation.md) and run the commands from the repository root in the same terminal. The steps below recreate the clinic data from [Generate your first synthetic dataset](tutorial_synthetic-data.md) in a fresh directory.

## Add the agent

Create `privacypark/generators/actors/tutorial_rowcopy.py` and save this code in it.

```python
from collections.abc import Mapping

import pandas as pd

from privacypark.generators.actors.base import AbstractActor
from privacypark.generators.builtin.models import ResampleModel
from privacypark.generators.registry import register_provider


@register_provider(
    "tutorial_rowcopy",
    nominal_encoder="passthrough",
    continuous_encoder="passthrough",
)
class TutorialRowCopyActor(AbstractActor[ResampleModel]):
    @staticmethod
    def _load_models() -> Mapping[str, type[ResampleModel]]:
        return {"resample": ResampleModel}

    def generate(self, model: ResampleModel, count: int) -> pd.DataFrame:
        return model.sample(count, replace=True)
```

`AbstractActor` builds the model and passes the prepared input to its `fit` method. `ResampleModel` stores those rows. Our `generate` method asks it to draw `count` whole rows with replacement, so it can draw the same row again. The `passthrough` settings pass the visit reasons and numeric ages through without encoding them as category codes or scaling them.

Ask the registry to resolve the model name.

```bash
pixi run --frozen python - <<'PY'
from privacypark.generators.registry import GeneratorRegistry

provider, model_name = GeneratorRegistry.resolve_provider("tutorial_rowcopy:resample")
print(provider.actor.__name__)
print(model_name)
PY
```

```text
TutorialRowCopyActor
resample
```

Notice how the two parts of `tutorial_rowcopy:resample` match the code. The provider name matches the module filename and `@register_provider` argument. The model name matches the key in `_load_models`.

## Run the agent from a workflow

Create the source CSV and its domain file.

```bash
mkdir -p workspace
tutorial_dir=$(mktemp -d workspace/custom-agent-tutorial.XXXXXXXX)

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

The domain marks `visit_reason` as `nominal` and the numeric `age_years` as `continuous`. Notice the four distinct ages in the source. We’ll check that each copied age is still paired with its original visit reason.

Create `workflow.yaml` and set `model` to the name you just resolved. The workflow calls this generator `copied-visits` and passes `synth_count` as `count` to `generate`.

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
  copied-visits:
    model: tutorial_rowcopy:resample

modules:
  generation:
    reps: 1
    sample_count: null
    synth_count: 6
    output_path: ${workdir:}/generation
YAML

pixi run --frozen privacypark "$tutorial_dir/workflow.yaml" --no-rich-ui
synthetic_csv="$tutorial_dir/generation/rep=0/model=copied-visits/visits.sample.synthetic.csv"
cat "$synthetic_csv"
```

You should see six visits below the header.

```csv
visit_reason,age_years
asthma follow-up,47
blood pressure review,59
blood pressure review,73
blood pressure review,59
blood pressure review,59
asthma follow-up,47
```

Notice that the output folder uses the workflow label `copied-visits`. Every generated visit keeps its original reason and integer age together.
