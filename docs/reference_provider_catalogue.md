# Catalogue of providers and generators

See [How PrivacyPark runs each model](explanation_models.md) for further details on supported models and privacy parameters.

| Provider | Generator | Naming | Privacy Parameters |
|----------|-----------|--------|-------------------|
| builtin | Head | builtin:head | - |
| builtin | Resample | builtin:resample | - |
| builtin | Independent Histograms | builtin:indhist | - |
| RAP | RAP | rap:rap | - |
| RAP | RAP-DP | rap:rapsoftmax | epsilon (fit_params) |
| SDV | CTGAN | sdv:CTGANSynthesizer | - |
| SDV | GaussianCopula | sdv:GaussianCopulaSynthesizer | - |
| SDV | TVAE | sdv:TVAESynthesizer | - |
| SDV | CopulaGAN | sdv:CopulaGANSynthesizer | - |
| SDV | (any other model) | `sdv:<model>` | - |
| synthcity | CTGAN | synthcity:ctgan | - |
| synthcity | RTVAE | synthcity:rtvae | - |
| synthcity | (other enabled plugins) | `synthcity:<model>` | Plugin specific |
| PrivatePGM | AIM | privatepgm:aim | epsilon, delta (model_params) |
| PrivatePGM | MST | privatepgm:mst | epsilon, delta (model_params) |
| dpart | Independent | dpart:independent | epsilon (model_params) |
| dpart | PrivBayes | dpart:privbayes | epsilon (model_params) |
| dpart | DPSynthpop | dpart:dpsynthpop | epsilon (model_params) |
| CTAB-GAN | CTAB-GAN+ | ctabgan:ctabganplus | - |
| TableDiffusion | TableDiffusion, WGAN, PATEGAN, DPautoGAN | tablediffusion:tablediffusion, tablediffusion:wgan, tablediffusion:pategan, tablediffusion:dpautogan | epsilon_target, delta (model_params) |
| TabPFN | TabPFN | tabpfn:tabpfn_unsupervised | - |
| dpmm | AIM | dpmm:aim | epsilon, delta (model_params) |
| dpmm | MST | dpmm:mst | epsilon, delta (model_params) |
| dpmm | PrivBayes | dpmm:privbayes | epsilon, delta (model_params) |
| RAP++ | RAP++ | rappp:rappp | epsilon (fit_params) |
| Synthyverse | arf, cdtd, ctgan, smote, synthpop, tabcascade, tabddpm, tabdiff, tabsyn, tvae, univariate, xgbddpm, xgbdiffusion | `synthyverse:<model>` | - |
| MOSTLY AI | TabularARGN | mostlyai:argn | differential_privacy (model_params) |
| MOSTLY AI | LanguageModel | mostlyai:lm | differential_privacy (model_params) |
| be-great | GReaT | begreat:great | - |
| REaLTabFormer | REaLTabFormer | realtabformer:tabular | - |
| TTVAE | TTVAE | ttvae:ttvae | - |
