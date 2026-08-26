# Suitability

This folder contains everything needed to infer capability profiles for AI models from benchmark performance data and compute suitability scores against workforce task demands.

## Overview

The suitability pipeline has three main stages:

1. **Build an ability matrix** — quantify the importance of each cognitive capability for each task or role using questionnaire data from workers
2. **Infer capability profiles** — fit a Bayesian IRT model to benchmark performance to estimate capability levels
3. **Compute suitability scores** — compare capability profiles to task importance profiles to produce interpretable suitability scores

Pre-computed outputs are provided at each stage so you can run any step independently.

## Quick Start with Pre-computed Data

To go straight to suitability scoring using the pre-computed production profiles and ability matrices:

```bash
python -m Suitability.scripts.run_suitability \
    --agents gpt-4o-mini o4-mini gemini-2.5-flash \
             gemini-3-flash-preview gemini-3.1-pro-preview gpt-5-nano \
    --idata-base Suitability/data/results/llm_shared_tau1 \
    --cluster-map Suitability/data/processed/annotations_battery_8d_cluster_map.json \
    --ability-matrix Suitability/data/processed/ability_matrix_combined.csv
```

The defaults are the production configuration described in [Suitability Scoring](#suitability-scoring); you should not need to pass any tuning flags.

## 1. Build an Ability Matrix from Questionnaire Data

An ability matrix encodes how important each cognitive capability is for each workforce task or role, derived from worker survey responses. Each respondent allocates 100 points across 5 of the 18 capabilities for each task they rate.

Pre-built matrices are provided at `Suitability/data/processed/ability_matrix_combined.csv` (all respondents) and `Suitability/data/processed/ability_matrix_combined_domain_<DOMAIN>.csv` (per domain: `AOP`, `CMH`, `HSC`, `MMR`, `NDP`, `WL`, `all`). To build your own from questionnaire data:

```bash
# All participants, all domains
python -m Suitability.scripts.build_ability_matrix \
    --companies Suitability/data/raw/company_data.csv \
    --online Suitability/data/raw/online_data.csv \
    --output Suitability/data/processed/ability_matrix_combined.csv

# Specific domain only (e.g. domain 3 = NDP: Numerical, Data, or Programming)
python -m Suitability.scripts.build_ability_matrix \
    --companies Suitability/data/raw/company_data.csv \
    --online Suitability/data/raw/online_data.csv \
    --domain 3 \
    --output Suitability/data/processed/ability_matrix_NDP.csv

# Online participants only
python -m Suitability.scripts.build_ability_matrix \
    --online Suitability/data/raw/online_data.csv \
    --source online \
    --output Suitability/data/processed/ability_matrix_online.csv

# Build matrices for all domains in one run
python -m Suitability.scripts.build_ability_matrix \
    --companies Suitability/data/raw/company_data.csv \
    --online Suitability/data/raw/online_data.csv \
    --all-domains \
    --output Suitability/data/processed/ability_matrix
```

The questionnaire template is at `Suitability/data/raw/questionnaire_template.csv`. The `--companies` and `--online` flags correspond to data collected directly from company employees and from an online panel respectively; both are optional and can be used in combination.

### Selection weighting

Because each respondent distributes points over only 5 of 18 capabilities, the 13 capabilities they did *not* select are meaningful zeros, not missing data. Each cell is therefore the mean points **per task attempter** — the number of respondents who rated that task at all — rather than per capability *selector*. A capability chosen by few respondents correctly scores low.

Dividing by the selector count instead would rescale every capability to the same range and produce near-uniform importance across capabilities, which erases the differences between tasks that the whole exercise is meant to measure.

### Excluded capabilities

Two capabilities are dropped from every ability matrix by default: **Prospective Memory (ProsM)** and **Attention and Inhibitory Control (AaIC)**. Both failed the inter-rater reliability screen applied to the benchmark demand annotations, so excluding them here keeps the importance matrices aligned with the capability set used for inference. Pass `exclude_caps=None` to `build_ability_matrix()` to retain them.

### Work Domains

| # | Type | Sub-type | Acronym |
|---|------|----------|---------|
| 1 | Manual-physical | Warehouse or logistics | WL |
| 2 | Manual-physical | Manufacture, maintenance, or repair | MMR |
| 3 | Computer-digital | Numerical, data, or programming | NDP |
| 4 | Computer-office | Admin, organisational, or planning | AOP |
| 5 | Computer-office | Customer service, marketing or HR | CMH |
| 6 | Face-to-face | Hospitality, sales, or client care | HSC |

## 2. Infer Capability Profiles

### Preparing annotations

The two LLM annotation runs (`annotations_gpt4o.csv`, `annotations_gemini.csv`) are combined into a consensus set, dropping the two capabilities that failed the reliability screen:

```bash
python -m Suitability.scripts.build_consensus_annotations \
    --gpt4o Suitability/data/processed/annotations_gpt4o.csv \
    --gemini Suitability/data/processed/annotations_gemini.csv \
    --exclude ProsM AaIC \
    --output Suitability/data/processed/annotations_consensus \
    --zscore-output Suitability/data/processed/annotations_consensus_zscored
```

`--output` is a path *prefix*: `.csv` and `_meta.json` are appended. The z-scored file standardises each rater per capability before averaging; it is used only to derive the clustering below, free of per-capability scale and offset artefacts, while the raw-mean file supplies the actual demand values.

Highly correlated capabilities assign similar demands to the same items, leaving the model no basis to separate them. Clustering merges those groups into aggregate dimensions, which is what the production fits use:

```bash
python -m Suitability.scripts.cluster_capabilities \
    --annotations Suitability/data/processed/annotations_consensus.csv \
    --group-source Suitability/data/processed/annotations_consensus_zscored.csv \
    --cluster-names Suitability/config/battery_cluster_names.json \
    --n-clusters 8 \
    --output figures/clustering \
    --merged-output Suitability/data/processed/annotations_battery_8d --no-show
```

Run without `--n-clusters` first to inspect the dendrogram and choose a cut. `--cluster-names` supplies the display names for the merged dimensions; without it, clusters are named by joining their members.

Both outputs are provided pre-computed, so you can skip straight to fitting.

### Fitting (production: shared intercept)

**Fit all AI systems jointly with a single shared intercept.** Soft-min pooling is shift-equivariant, so with a *free per-agent* intercept an agent's overall capability *level* slides unidentified against its own intercept. The profile *shape* — the contrasts between dimensions — stays identified either way, but the level does not, and suitability ranking degrades toward chance as a result. One intercept shared across agents removes that freedom and identifies each agent's level relative to the others.

```bash
python -m Suitability.scripts.refit_shared_intercept_real \
    --agents gpt-4o-mini o4-mini gemini-2.5-flash \
             gemini-3-flash-preview gemini-3.1-pro-preview gpt-5-nano \
    --battery Suitability/data/processed/annotations_battery_8d.csv \
    --tau 1.0 --mu-c 3.0 --sigma-c 0.8 \
    --output Suitability/data/results/llm_shared_tau1
```

This writes one single-agent `.nc` per agent (plus `_meta.json`), which drop straight into `run_suitability.py` and `visualize_profiles.py`. Pre-computed fits for all six agents are in `Suitability/data/results/`. Add `--also-independent` to additionally fit the matched free-intercept baseline as a diagnostic.

### Fitting a single agent

`run_inference.py` fits one agent at a time with a free intercept. Use it for exploratory single-agent work; its levels are **not** comparable across separately fitted agents, so do not rank agents from these fits.

```bash
python -m Suitability.scripts.run_inference \
    --mode llm \
    --results Suitability/data/raw/gpt-4o-mini_results.csv \
    --annotations Suitability/data/processed/annotations_consensus.csv \
    --agent-name gpt-4o-mini \
    --output Suitability/data/results/llm_single
```

To infer profiles for a subset of capabilities, add e.g. `--capabilities EM SM WM L MC`.

Inference can take several minutes. The output is an ArviZ InferenceData file saved to the specified output folder.

## 3. Compute Suitability Scores

Match inferred capability profiles against task importance profiles:

```bash
# Production defaults
python -m Suitability.scripts.run_suitability \
    --agents gpt-4o-mini o4-mini \
    --idata-base Suitability/data/results/llm_shared_tau1 \
    --cluster-map Suitability/data/processed/annotations_battery_8d_cluster_map.json \
    --ability-matrix Suitability/data/processed/ability_matrix_combined.csv

# Domain-specific matrix
python -m Suitability.scripts.run_suitability \
    --agents gpt-4o-mini o4-mini \
    --idata-base Suitability/data/results/llm_shared_tau1 \
    --cluster-map Suitability/data/processed/annotations_battery_8d_cluster_map.json \
    --ability-matrix Suitability/data/processed/ability_matrix_combined_domain_NDP.csv
```

Results are saved to `Suitability/data/results/` by default.

**Key options** (all defaulted to the production configuration):

- **`--power`** (default `0`): controls compensability of the weighted power mean. `p=0` is the geometric mean — the scale-appropriate neutral midpoint for ratio-scale `theta`, where the meaningful notion of "average" is multiplicative. `p=1` is the arithmetic mean (fully compensatory); negative `p` approaches the weakest-link minimum. Powers `≤ 0` require ratio-scale capabilities, which `--use-ratio` supplies by default.

- **`--sharpness`** (default `1`): exponent applied to the importance weights before normalisation. `s=1` uses the raw measured weights with no sharpening; larger values artificially concentrate weight on the top-rated capabilities.

- **`--kappa`** (default `nt`): Dirichlet concentration for propagating uncertainty in the importance weights. `nt` derives an empirical per-task `kappa_t ≈ n_t` from questionnaire attempter counts, so tasks rated by fewer respondents get wider intervals. Pass a float for a fixed global value. This affects interval width only — never the ranking.

- **`--cluster-map`**: required when the fit used clustered capabilities (as the production fits do). Each cluster's posterior is broadcast to its constituent canonical capabilities so scoring runs against the full ability matrix.

- **`--column-normalize`** (off by default): min-max normalises each capability column across tasks, converting absolute importance into *relative* importance. This was previously needed to compensate for near-uniform ability matrices; with selection weighting the raw matrices already discriminate between tasks, so it is no longer recommended. Note that column normalisation is fitted separately per matrix, so scores from different domain matrices are not comparable on the same scale.

- **`--log-suitability`** (on by default): reports scores on the log-capability (`c`) scale, which equalises the multiplicative error bars. Pass `--no-log-suitability` for linear `theta`.

## 4. Visualise Capability Profiles

```bash
python -m Suitability.scripts.visualize_profiles \
    --agents gpt-4o-mini o4-mini \
    --idata-base Suitability/data/results/llm_shared_tau1 \
    --abilities Suitability/config/abilities_battery_8d.csv \
    --annotations Suitability/data/processed/annotations_battery_8d.csv \
    --output figures/
```

Pass `--abilities Suitability/config/abilities_battery_8d.csv` when plotting the clustered production fits so the eight aggregate dimensions get their acronyms. Add `--plot-forest` to include forest plots of posterior distributions in addition to radar plots.

## The Capability Framework

### 18 Cognitive Capabilities

| # | Capability | Acronym | Description |
|---|-----------|---------|-------------|
| 1 | Episodic Memory | EM | Remembering previous events |
| 2 | Semantic Memory | SM | Remembering facts and information |
| 3 | Procedural Memory | ProcM | Remembering how to perform learned tasks |
| 4 | Prospective Memory | ProsM* | Remembering to do planned actions |
| 5 | Working Memory | WM | Holding multiple pieces of information at once |
| 6 | Attention and Inhibitory Control | AaIC* | Controlling behaviours to focus on tasks |
| 7 | Cognitive Flexibility | CF | Switching between tasks or adapting |
| 8 | Mental Simulation | MS | Imagining possible future scenarios |
| 9 | Planning | P | Mapping out strategies to achieve goals |
| 10 | Metacognition | MC | Assessing own thoughts and performance |
| 11 | Perception and Pattern Recognition | PaPR | Noticing relevant details |
| 12 | Functional Perception | FP | Recognising appropriate roles for objects or people |
| 13 | Spatial Reasoning and Navigation | SRaN | Reasoning about size, space, and distance |
| 14 | Object Permanence | OP | Understanding objects exist when not visible |
| 15 | Causal Reasoning | CR | Understanding cause and effect |
| 16 | Theory of Mind | ToM | Reasoning about others' goals and beliefs |
| 17 | Emotion Perception and Empathy | EPaE | Connecting with others' feelings |
| 18 | Language | L | Using language to communicate |

\* Excluded from the production pipeline — both failed the inter-rater reliability screen. The remaining 16 are used for annotation and ability matrices.

### 8 Clustered Dimensions

The production fits reduce the 16 retained capabilities to 8 aggregate dimensions by merging groups whose demand profiles are too correlated to separate (`Suitability/data/processed/annotations_battery_8d_cluster_map.json`):

| Dimension | Acronym | Constituents |
|-----------|---------|-------------|
| Social Cognition | SC | EPaE, ToM |
| Instrumental Reasoning | IR | CR, FP |
| Information Integration & Control | IIC | CF, MC, PaPR, WM |
| Action Planning & Simulation | APS | MS, P, ProcM, SRaN |
| Language | L | L |
| Semantic Memory | SM | SM |
| Episodic Memory | EM | EM |
| Object Permanence | OP | OP |

## The Bayesian Model

The model uses Measurement Layouts ([arXiv:2309.11975](https://arxiv.org/abs/2309.11975)) to infer latent capability levels from binary performance data.

For agent *i* on item *j* requiring capability *k*:

```
c[k] ~ Normal(mu_c, sigma_c)                    # Log-scale capability
delta[j,k] = exp(lambda * D[j,k])               # Difficulty for item j, capability k
margin[j,k] = c[k] - lambda * D[j,k]            # Log-ratio of capability to difficulty
z[j] = -log(mean_k(exp(-tau * margin))) / tau   # Log-odds (soft-min pooling, tau = 1)
p[j] = sigmoid(z[j])                            # Success probability
Y[j] ~ Bernoulli(p[j])                          # Observed outcome
```

`D[j,k]` is the demand level (0–5) for capability *k* on item *j*, as annotated by the LLM annotator. A positive margin means the agent's capability exceeds the item's demand.

### Pooling Methods

| Method | Behaviour | Recommendation |
|--------|-----------|---------------|
| `softmin`, `tau=1` | Non-compensatory — the weakest capability limits success | **Production default** — maximises worst-dimension parameter recovery |
| `add` + `normalize` | Compensatory — capabilities substitute for each other; scale-invariant | Use when substitution between capabilities is theoretically motivated |
| `add` | Compensatory, but logit scale grows with the number of active capabilities | Avoid for multi-capability items |

Soft-min is shift-equivariant, so it must be fitted with a shared intercept across agents — see [Fitting (production: shared intercept)](#fitting-production-shared-intercept).

## Suitability Scoring

Suitability scores combine inferred capabilities with task importance profiles using a weighted power mean:

```
S_task = (sum_k w[k] * theta[k]^p)^(1/p)        # p = 0 is the geometric mean limit
```

Where `w[k]` are importance weights from the ability matrix, `theta[k] = exp(c[k])` are posterior capability samples, and `p` is the compensability power. Uncertainty is propagated by sampling over both the capability posterior and the Dirichlet-perturbed importance weights.
