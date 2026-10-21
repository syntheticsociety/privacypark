# How PrivacyPark runs each model

PrivacyPark supports a broad range of providers and models. We aim to provide a consistent and seamless interface for fitting, generating, and benchmarking manysynthetic data, which requires making some choices and breaking changes to models. For each model, we follow the following principles:

1. We remain faithful to the original implementation we run. When an implementation diverges from the original paper, we do not patch the code.
2. We aim to fix any major differential privacy bug that would lead to overgenerous utility at a given privacy budget.
3. We do not fix most implementation bugs, unless they directly affects our benchmark (e.g. a provider not supporting a column type, an issue in small files with constant columns, etc.). In these cases, we aim for small, targeted fixes that do not change the model's behaviour in other cases.


## Preprocessing and profiles

PrivacyPark provides a consistent interface that takes a tabular dataset and generates synthetic data across providers and models. All providers we run have different requirements and format for input data. Some need floating points and integers, while others using LLMs benefit from the complete input characters.

We encode input data using population parameters provided in `<stem>.domain.json`. This includes numerical ranges and precision for continuous variables, nominal categories for categorical variables, and ordering for ordinal variables. Providers receive encoded data using the below representations: representations below; ordered labels use codes throughout.

| Providers | Nominal variables | Continuous variables | Ordinal variables |
|---|---|---|---|
| builtin, synthyverse, mostlyai, begreat, realtabformer, ttvae | Text | Unchanged | Ordered codes |
| sdv, synthcity | Text | Scaled to [0, 1] | OrderedCodes |
| ctabgan, tablediffusion, tabpfn, dpmm, rappp | Category codes | Scaled to [0, 1] | Ordered codes |
| privatepgm, dpart, rap | Category codes | Shared bin codes | Ordered codes |

When required, we bin variables into equal-width intervals (32 by default, set using `preprocessing.continuous_binning`), and decode samples uniformly
inside each bin. When decoding, we clip numbers to the widest, population range, and round to the original population precision.

Some models fail with too few, constant columns. Without loss of generality, columns already constant in the population or entirely missing in training samples are removed before fitting and restored after generation. With one exception: if a dataset has only one column, it is passed to the provider.

We record in an output  `<stem>.profile.json` file runtime information such as status, timing, and other metadata.

| Fields | Meaning |
|---|---|
| `constant_columns` | Removed columns, including those entirely missing in the training sample |
| `rows_requested`, `rows_returned` | Requested and returned number of rows |
| `minmax_clamped_share`, `passthrough_clamped_share` | Per-column share of generated numbers outside population range |
| `passthrough_unknown_label_share` | Per-column share of unknown generated text labels |
| `training_rows`, `row_limit` | TabPFN's selected row and device limit |


The script `python scripts/summarize_profiles.py <output-dir>` aggregates short outputs and reports row counts alongside timings.

## Privacy budget

Once again, the providers we include have different approaches for providing privacy guarantees, and different ways of calculating or reporting differential privacy budget. We made small changes to ensure that, by default, categories, bounds, bins are assumed to be public knowledge. This models a data holder releasing, e.g., census data while assuming that the categories and ranges are public knowledge. In very small samples, we consider this to be a reasonable assumption that betters protects privacy.

We aim to report privacy accounting for all models, especially given that some can rewrite or use non-standard parameters. Private-PGM, dpmm, RAPSoftmax, and RAP++ default to `delta=1e-9` and record `delta` and `cdp_rho`. dpmm PrivBayes reports measurement rho only, excluding
selection and preprocessing. TableDiffusion and MOSTLY AI default to `delta=1e-5`. dpart uses `epsilon` alone.

# Models

## builtin

`head` returns rows in the same order as in the input file. `resample` samples without replacement unless `gen_params.replace=true`. `indhist` resamples within each
column independently.

## sdv

We use SDV 1.34.3 with its `sdv.single_table` classes, including GaussianCopula, CTGAN, TVAE, and CopulaGAN synthesizers. 

## synthcity

We use SynthCity 0.2.12. Its own encoder treats columns with more than ten distinct values as continuous, including ordinal codes. Its models that require PyTorch  reset the training seed to zero. We set `model_params.strict=false` to preserve duplicates: otherwise, SynthCity can hang while sampling and remove repeated rows that matter in small datasets with few, similar rows and columns.

Three SynthCity models have known privacy bugs that we have not patched. We keep them available, but their results should not be read as carrying the configured DP guarantee:

- `synthcity:aim` re-runs AIM on the private data for every sampling attempt, without composing the privacy cost of these repeated fits. `privatepgm:aim` and `dpmm:aim` do not have this issue.
- `synthcity:privbayes` adds noise scaled for frequencies to raw counts, which is too little noise for the configured budget, and omits unobserved combinations from its noisy marginals, which reveals which combinations occur in the private data. `dpart:privbayes` and `dpmm:privbayes` do not have this issue.
- `synthcity:pategan` trains its student discriminator directly on private rows, outside the teachers' privacy accounting, so its reported epsilon understates the actual privacy loss.

## privatepgm

We use AIM and MST reference implementations but using mbi 2.0.0 (the library that fits their statistical models and generates synthetic rows). We upgraded mbi from 1.1.0 because its sampling logic could lose relationships between columns. We adapted both implementations to its new interface. We did another patch concerning MST’s treatment of rare categories: when it merges several categories into one bucket, that bucket contains noise from all of them. We corrected its weighting so the model does not give this noisier combined count too much influence.

## dpart

We use dpart 0.1.2 for PrivBayes, DPsynthpop, and its independent baseline. We made the following changes:

- We corrected a units error that made PrivBayes add too little privacy noise.
- We made dpart's histograms cover all categories listed in the public domain configuration.
- DPsynthpop's logistic regression limits the size of each row's numeric inputs. We calculate that limit from the public domain categories instead of from private data.
- Logistic regression needs at least two categories to train. For columns containing only one value, we instead generate values by sampling from category counts with privacy noise added (a noisy histogram).
- DPsynthpop generates one column at a time and can use values it has already generated to fill in another column. For example, the public domain may list both ‘dogs’ and ‘cats’, while the training sample contains only ‘cats’. The DP mechanism can still cause it to generate ‘dogs’. Previously, a model using animal type to generate, say, age would fail when given ‘dogs’. We fixed this by giving its input encoder the full public list of categories.
  
We identified two potentialy privacy issues that remain: DPsynthpop checks the private sample to choose which columns get histograms, and its classifiers learn output categories from that sample. This is not beeing accounted for in the privacy budget.

## dpmm

We use dpmm 0.1.9 which provides three models: AIM, MST, and PrivBayes. It uses PrivTree to learn numerical bins with differential privacy, allocating 10% of the privacy budget to binning and 90% to the model. We patched preprocessing to use public column types, ranges, and categories. We also patched PrivBayes because its noise calculation assumed a different scoring from what it used. We also fixed errors caused by duplicate binning boundaries and small datasets with one bin per column.

## rap

We used implementations of RAP and RAPSoftmax from [terranceliu/dp-query-release](https://github.com/terranceliu/dp-query-release). RAP fits exact counts without differential privacy. RAPSoftmax privately selects counts and adds noise before fitting them. We adapted them to use public categories and bins. We fixed rare crashes when no valid query remains or when the model matches the counts too precisely. We made a performance patch to RAP’s weighted query sampler with an equivalent implementation that supports a much larger number of categories. For RAPSoftmax, the code could spread privacy budget over many unused epochs, we patched to cap at the number of epochs actually used.

## rappp

We use the RAP++ implementation from amazon-science/relaxed-adaptive-projection. We adapted it to use public categories and bounds and to generate the correct number of requested rows. We patched two calculations of DP noise: the noise used to select queries now accounts for how much their error scores can change when one record is replaced, and the noise added to their answers accounts for every query measured in that round. For the latter, we changed this after noticing that the implementation measures all previously selected queries again each round, whereas the paper reuses their earlier noisy answers.

The original implementation could run out of memory while calculating too many random projections at once. We patched the code to batch random projections in groups of at most 256, and split the input into groups at at most 2,000 rows. Users can adjust the row and projection batch sizes through `max_number_rows` and `max_number_queries`.

## ctabgan

`ctabgan:ctabganplus` uses [CTAB-GAN+](https://github.com/Team-TUD/CTAB-GAN-Plus) without DP. The original implementation splits training and prediction, but we instead train on the whole sample. We fixed small issues including compatibility with newer NumPy versions, increased the supported input width, and ensured that samples smaller than a batch are trained on. We stop attempting to generate data after 100100 unsuccessful attempts instead of retrying indefinitely.

## tablediffusion

We use [TableDiffusion](https://github.com/gianlucatruda/TableDiffusion) implementations of `tablediffusion`, `wgan`, `pategan`, and `dpautogan`. We fixed encoding of categorical variables so that category codes would not be treated as numerical values or included twice, fixed failures caused by overlapping column names, and added a temporary dummy category so diffusion can handle numerical-only datasets. We also patched its privacy accountant, which assumed a very narrow range of possible epsilon parameters, leading to overestimate privacy guarantees and prevent training at small budgets. All four models currently learn categories and bounds from private data.

`tablediffusion:dpautogan` has a known privacy accounting bug that we have not patched. It trains on fixed batches while its accountant assumes random sampling, and its autoencoder and discriminator stages each use the full delta budget. We keep it available, but its reported epsilon and delta understate the actual privacy loss.

## tabpfn

We use TabPFN 8.2.0 with its unsupervised ‘extension’ and v2.5 model weights. We limit training to 1,000 rows on CPU or 50,000 on GPU by default. We patched the code restore column types after fitting. We re-encode categories as consecutive integers in each samples and map generated values back to their original labels. Above ten categories, the extension predicts these integers using regression, imposing an artificial order; we retain that behaviour but round and clip its predictions to valid categories and reject non-finite outputs.

## synthyverse

 We use Synthyverse 0.2.7’s generators. We made changes to preserve column names and types, seed both fitting and sampling, and correctly repeat generated rows when every column is constant. We patched TabDDPM’s handling of numerical integer columns to avoid truncating generated values, and patched TabDiff’s tokenizer for numerical-only datasets. We require an explicit target for SMOTE and choose a non-constant column for XGBDDPM as target when none is supplied.

## mostlyai

We use MOSTLY AI Engine 2.6.2 for its tabular (`argn`) and language model (`lm`) generators. We reduce its default training time limit to six hours. For differentially private runs, we follow the library's approach called ‘value protection’, which groups rare categories and limits numerical extremes, and we reject DP budget allocations that would leave no budget for training. For the `lm` language model, we reject floating point fractional inputs currently affected by a rounding bug.

## begreat

We use be-great 0.0.14 with distilgpt2. We made changes to escape and restore labels containing text that its parser would otherwise split or mistake for missing values (e.g. the literal string "None" or "<NA>") as well as text including commas. We discard generated rows containing undeclared categories. The resulting synthetic data might therefore have fewer rows than requested.

## realtabformer

We use REaLTabFormer 0.2.4’s tabular model. We reduce the default training limit from 1,000 to 100 epochs, which also shortens its learning-rate schedule. We retain its critic, which checks every five epochs whether generated rows are unusually close to training rows compared with held-out rows and stops after two ‘failed’ checks. We patched its handling of text to preserve labels such as "01" as is, adjusted the allowed number length to accommodate the input values, and patched a formatting bug. Literal NaN and <NA> labels can still become missing values in columns that already contain missing data, we do not patch this but only warn.


## ttvae

We use [TTVAE](https://github.com/coksvictoria/TTVAE) with its default parameters. We pass nominal labels and continuous values through unchanged, as expected by TTVAE's own data preprocessing code. We added checks to flag unsupported inputs before training. We stop missing data being passed to TTVAE, although this could tentatively be relaxed in the future (TTVAE fails to generate continuous variables with missing values, not categorical). We removed `verbose=True` from `ReduceLROnPlateau` because the version of PyTorch we use no longer accepts that option. We also removed code that save checkpoint model files we do not use.

## Disabled models

We disabled a number of models for which we identified implementation issues. Models with known privacy bugs remain available and are flagged in their provider's section above.

| Model | Reason | Alternative |
|---|---|---|
| `synthcity:great` | Encoded values and 100-token limit distort generation | `begreat:great` |
| `tablediffusion:dpattentiongan` | Fails when run, references a missing privacy engine | Diffusion |
| `tablediffusion:dpattentionvae` | Fails immediately when ran, missing privacy engine | Diffusion |
| `realtabformer:relational` | Not suitable, requires two tables | `realtabformer:tabular` |

## Missing values in retained fitting columns

Providers and models handle missing values differently, and we could not find a consistent way to encode them.

| Provider | In continuous columns | In categorical columns |
|---|---|---|
| builtin | Copied | Copied |
| dpart, dpmm, rap, rappp, privatepgm | Rejected | Rejected |
| ttvae | Rejected | Rejected |
| ctabgan, tablediffusion | Rejected | Category code `-1` |
| synthcity ctgan, rtvae, ddpm | Library error | Category |
| Other synthcity plugins | Not checked | Category |
| synthyverse | Rejected | Library handling |
| tabpfn | Accepted, not generated | Category |
| sdv | Mean-filled for fit; independently restored at sample rate | Category |
| mostlyai | Learned | Learned |
| begreat | Text `None` | Text `None`, literal label escaped |
| realtabformer | Missing-value token | Token, see literal `NaN`/`<NA>` caveat above |
