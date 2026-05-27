# Overview

This folder contains the notebooks and scripts used to perform the computational benchmarking in the manuscript, along with follow-up analyses.

Experiments are grouped by prefix (`s0`, `s1`, `s2`, ...), and within each experiment, folders are ordered sequentially (`step1`, `step2`, `step3`, ...). Inside each folder, individual scripts follow the same stepwise naming convention so the execution order is always clear.

Scripts are also tagged by purpose:
- `p#` — model training
- `d#` — data processing
- `a#` — analysis

These identifiers are arbitrary and exist only for our own version tracking.

# Reproducibility and compute requirements

Many steps in this pipeline require substantial compute or external dependencies:
- **Hyperparameter sweeps** were run across a GPU cluster, training thousands of models per condition.
- **Baseline methods** (e.g. ProteinMPNN) each require their own repository and conda environment, plus custom wrapper scripts to log predictions through our `TrainingCache` class. Bundling all of this into one repo would make it bloated and unmaintainable.
- **Some inputs** (e.g. random subsets for low-N training) were generated stochastically and would differ if regenerated.

To keep the analysis reproducible without this infrastructure, we provide intermediate outputs — typically CSVs — at every compute-heavy boundary. Steps are tagged at both the folder level and within each folder to indicate if they are skippable. We tag the folders and scripts in the following manner so you can see exactly where to jump in:

- `[REQUIRED]` — must be run; no provided output
- `[SKIPPABLE]` — outputs are provided in the repo; you can start downstream
- `[RECOMMENDED START]` — the natural entry point for most users

If you have the compute and want to fully reproduce results, run everything from Step 1. Otherwise, jump to the first non-skippable step in each subsection.

# Data

Large datasets are not included in this repo due to size constraints.

- **DMS datasets** — download from Zenodo ([10.5281/zenodo.17620759](https://doi.org/10.5281/zenodo.17620759)) and place in `data/benchmark/datasets/`.
- **Zero-shot structures** — download from [ProteinGym](https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/ProteinGym_AF2_structures.zip), unzip, and place in `data/benchmark/ProteinGym_AF2_structures/`.

---

## (s0) Zero-shot benchmarking

Reproduces the zero-shot PLM benchmarking in the manuscript.

`s0_plm-zeroshot-evals`:
- **Step 1** `[SKIPPABLE - processed CSV provided]` — runs zero-shot predictions
- **Step 2** `[SKIPPABLE - processed CSV provided]` — processes data for graphing
- **Step 3** `[RECOMMENDED START]` — plots the data

---

## (s1) Neural network benchmarking

Benchmarks fully connected neural networks under both high-N and low-N training regimes, and compares MULTI-evolve against baseline methods. The pipeline runs: train models → process predictions into summary CSVs → analyze and plot.

| Step | Folder | Purpose | Skippable? |
|------|--------|---------|------------|
| 1a | `s1_step1_high-n_training` | Train high-N models + aggregate best configs | ✅ processed data in Step 2 provided |
| 1b | `s1_step1_low-n_training` | Sample subsets, train low-N models, aggregate best configs | ✅ processed data in Step 2 provided |
| 2 | `s1_step2_dataprocessing` | Summarize predictions across methods into CSVs | ✅ CSVs provided in `data/benchmark/training_cache` |
| 3 | `s1_step3_high-n_training_analysis` `s1_step3_low-n_training_analysis` | Notebooks that generate manuscript figures | **Recommended start** |

**Most users should jump to Step 3** and run the analysis notebooks against the provided CSVs. Steps 1–2 are documented for users with the compute to fully reproduce training and the willingness to set up external method repos.

### High-N training

**Start here:** Step 3. Steps 1–2 produced `train_configs.csv`, which is already provided.

`s1_step1_high-n_training`:
- **Step 1** `[SKIPPABLE — train_configs.csv provided]` — hyperparameter tuning. A separate script trains models on encodings other than one-hot.
- **Step 2** `[SKIPPABLE — train_configs.csv provided]` — aggregates the best configs from across the GPU cluster into a single summary CSV.
- **Step 3** `[RECOMMENDED START]` — uses the best models to predict on the full test set, saving predictions to a pkl via `TrainingCache`.

### Low-N training

**Start here:** Step 5. Steps 1–4 produced the random subsets and `train_configs.csv`, both already provided in `data/benchmark/`.

`s1_step1_low-n_training`:
- **Step 1** `[SKIPPABLE — subsets provided]` — samples random subsets for low-N training. **Re-running this generates *different* subsets** and would not reproduce the manuscript splits. However, we provide the original output of this script originally generated from this script for reproducibility, which Step 2 uses.
- **Step 2** `[SKIPPABLE — subsets provided]` — saves low-N datasets from the summary CSV from the previous step.
- **Step 3** `[SKIPPABLE — train_configs.csv provided]` — model training.
- **Step 4** `[SKIPPABLE — train_configs.csv provided]` — aggregates best configs across the cluster.
- **Step 5** `[RECOMMENDED START]` — uses best models to predict on the full test set, saving predictions via `TrainingCache`.

### Data processing

`s1_step2_dataprocessing` summarizes metrics across methods and outputs a CSV.

For MULTI-evolve, the script runs end-to-end. For other benchmarked methods (e.g. ProteinMPNN), generating cached results required external repos and custom wrapper scripts — see the Reproducibility section above. We ship the already-processed CSVs in `data/benchmark/training_cache`; the scripts here document how those CSVs were produced.

Test-set construction rules:
- **d5 scripts** `[SKIPPABLE — processed CSV provided]` — when evaluating across the full test set, restrict to variants with 3–10 mutations (the ideal extrapolation range). When evaluating a specific mutational load (e.g. all 4-mutation variants), the test set must contain ≥30 variants.
- **d6 script** `[SKIPPABLE — processed CSV provided]` — when evaluating across the full test set: training on singles or singles+doubles uses test variants with ≥3 mutations; training on singles+doubles+triples uses test variants with ≥4 mutations. Specific mutational loads still require ≥30 variants.

### Analysis

`s1_step3_high-n_training_analysis` and `s1_step3_low-n_training_analysis` contain notebooks that consume the processed CSVs above and generate manuscript figures:

- **a6** — effect of training-set mutational load on model performance
- **a7** — MULTI-evolve vs. baseline methods
- **a8** — comparison of encoding methods for simple neural networks
- **a9** — effect of training mutational load, stratified by test mutational load
- **a11** (low-N) — MULTI-evolve performance in low-N regimes

---

## (s2) Comparison with linear baseline

Extends the s1 benchmarking with a Ridge Regression baseline, using the same folds as the neural network experiments. Only one-hot encoding is compared.

| Step | Folder | Purpose | Skippable? |
|------|--------|---------|------------|
| 1 | `s2_step1_high-n_training` `s2_step1_low-n_training` | Train Ridge Regression models on s1 folds | ✅ processed data in Step 2 provided |
| 2 | `s2_step2_dataprocessing` | Process s2 training outputs (with cross-fold ensembling) | ✅ CSV and parquet files provided in `data/benchmark/training_cache` |
| 3 | `s2_step3_high-n_training_analysis` `s2_step3_low-n_training_analysis` | Notebooks comparing FCNNs vs. Ridge | **Recommended start** |

**Most users should jump to Step 3** and run the analysis notebooks against the provided CSV and parquet files. Steps 1–2 are documented for users who want to reproduce training from scratch.

### Training

`s2_step1_high-n_training` and `s2_step1_low-n_training` each contain a single training script.

- **Step 1** `[REQUIRED if reproducing from scratch]` — trains Ridge Regression models on the same folds used in s1.

### Data processing

`s2_step2_dataprocessing` processes the s2 training outputs.

- **d8 script (high-N)** `[SKIPPABLE — processed CSV provided]` — same test-set construction rules as d6 (see s1). The key difference: for a given training condition (e.g. Ridge on singles), d8 averages predictions across folds *before* computing metrics, effectively ensembling the fold models. This generally improves model performance.
- **d9 script (low-N)** `[SKIPPABLE — processed CSV provided]` — same as d6 (see s1) except different pre-filtering conditions for the data. Specific mutational loads still require ≥30 variants.
- **d10 script (high-N)** `[SKIPPABLE — processed CSV provided]` — bootstrap-based comparison between FCNN and Ridge (`RidgeCV`) at training mutational load 2 (i.e. train on singles and doubles), parallelized across processes. Outputs the percent-difference / significance tables consumed by the per-protein analysis notebooks (e.g. a17). A `d10_..._checker.ipynb` notebook is provided for sanity-checking the script's outputs.

### Analysis

Note: a24 / a24b are *not* CSV-only — they re-fit RidgeCV per low-N replicate and re-instantiate the FCNN with `use_cache=True` (so they pick up cached `.pth` checkpoints when available, otherwise retrain). They require `train_configs.csv` plus the low-N dataset CSVs under `data/benchmark/`, and benefit from the cached FCN checkpoints from Step 1.

`s2_step3_high-n_training_analysis`:

- **a12** — heatmaps for metrics comparing FCNNs to Ridge Regression
- **a13** — scatterplots of multimutant predicted vs. measured activities
- **a15** — alternative plots comparing FCNNs to Ridge Regression
- **a17** — per-protein grid of Spearman percent-difference comparing FCNNs to Ridge Regression

`s2_step3_low-n_training_analysis`:

- **a14** — heatmaps for metrics comparing FCNNs to Ridge Regression
- **a16** — alternative plots comparing FCNNs to Ridge Regression
- **a23** — more plots comparing FCNNs to Ridge Regression
- **a24** — plots comparing predicted vs. measured epistasis residuals for both FCNN and Ridge models
- **a24b** — plots comparing predicted vs. measured model coefficients for both FCNN and Ridge models

---

## (s3) Epistasis benchmarking

Trains Ridge and FCNN ensembles on epistatic-filtered double-mutant subsets and evaluates whether models recover non-additive (epistatic) signal as the training set is enriched for higher-epistasis doubles. The pipeline runs: generate subsets → HP-tune FCNNs → extract best configs → evaluate Ridge + FCNN on the held-out test set and on the train+val residuals → process predictions → analyze.

| Step | Folder | Purpose | Skippable? |
|------|--------|---------|------------|
| 1 | `s3_step1_epistasis_training` | Generate epistatic-filtered subsets, HP-tune FCNNs, evaluate Ridge + FCNN ensembles | ✅ processed CSV in Step 2 provided |
| 2 | `s3_step2_dataprocessing` | Aggregate TrainingCache predictions into a single summary CSV | ✅ CSV provided in `data/benchmark/training_cache` |
| 3 | `s3_step3_epistasis_analysis` | Notebooks that generate manuscript epistasis figures | **Recommended start** |

**Most users should jump to Step 3** and run the analysis notebooks against the provided CSV. Steps 1–2 are documented for users who want to reproduce training from scratch.

### Training

`s3_step1_epistasis_training`:
- **Step 1** `[SKIPPABLE — subset CSVs provided]` — builds the epistatic-filtered double-mutant subsets (5 epistasis bins × 3 replicates per dataset) plus the singles-only and random-doubles controls. Seeded by `CONTROL_RANDOM_SEED = 42`, so re-running deterministically reproduces the manuscript subsets.
- **Step 2** `[SKIPPABLE — train_configs.csv provided]` — hyperparameter tuning for FCNNs
- **Step 3** `[SKIPPABLE — train_configs.csv provided]` — Same as Step 2 but models are trained using indicator (pair-wise) encoding.
- **Step 4** `[SKIPPABLE — train_configs.csv provided]` — identifies best model architectures per condition
- **Step 5** `[REQUIRED if reproducing from scratch]` — evaluate ensembles on the held-out test set
- **Step 6** `[REQUIRED if reproducing residual analyses]` — same as Step 5, but predicts on the train+val variants for the double-mutant epistatic-residuals analysis and model coefficient analysis

### Data processing

`s3_step2_dataprocessing`:
- **d8 script** `[SKIPPABLE — processed CSV provided]` — same as d8 script in `s2_step2_dataprocessing`
- **d11 script** `[SKIPPABLE — processed CSVs provided]` — Coefficient-absorption test. Reuses the Step 6 train+val prediction caches (from the previous section) to proxy per-single-mutation "coefficients" (ensemble-averaged predicted activity of single i) under each epistatic condition, joins against the mean signed epistasis residual `mean_epi_i` for doubles in that condition that contain single i, and writes `per_protein.csv` (mean ± std across the 3×3 = 9 r_add/r_epi pairings per condition) and `per_pairing.csv` (full detail) into `data/benchmark/training_cache/multievolve/p8_hyperparameter_tuning_for_epistatic_residuals/`. Consumed by a29 / a29b.
- **d12 script** `[SKIPPABLE — processed CSV provided]` — paired Δ-Spearman on shared multi-mutants (i.e. multi-mutants that contain at least one single mutant found in the set of mutations derived from the double mutants in the r_epi training set). For each (dataset, model, encoding, epistatic_condition, r_epi, r_add) pairing, fixes the test population to test-set variants with ≥3 mutations whose constituent singles intersect the singles found across r_epi's training doubles, then computes `delta_rho = rho_epi − rho_baseline` on that shared population. r_epi refers to the training replicate for the epistatic condition, and r_add refers to the training replicate for the additive condition. Output: `data/benchmark/training_cache/index_processed_d12_paired_spearman_p8_epistasis.csv`. Consumed by a27 (paired variant).
- **d13 script** `[SKIPPABLE — processed CSV provided]` — per-double predicted vs. measured epistatic-residual metrics. Reads the same Step 6 (from the previous section) caches as d11, builds `pred(A/B) − pred(A) − pred(B)` per fold (averaged across folds where all three predictions exist), joins to the measured per-double residual from the original DMS CSV (standard or WT-normalized, matching Step 1), and uses the values to calculate summary metrics. Output: `per_subset.csv` alongside d11's outputs. Consumed by a30 / a31.

### Analysis

Note on cache dependencies: a few notebooks here cannot be run from a fresh clone because they read artifacts that aren't shipped in the repo. **a29b and a31 walk the Step 6 per-fold prediction pickles** under `training_cache/multievolve/p8_hyperparameter_tuning_for_epistatic_residuals/{onehot,indicator}/` — only the top-level d11/d13 CSVs in that directory are shipped, not the per-fold pickles. Running a29b and a31 therefore requires re-running the relevant training/Step 6 work.

`s3_step3_epistasis_analysis`:

- **a18** — Spearman summaries across all proteins and epistasis data subsets included in the epistasis benchmarking
- **a19** — sanity check on sampled epistasis data subset construction: per-bin distributions of `|y_i| + |y_j|`
- **a19b** — sanity check on sampled epistasis data subset construction: per-bin distributions of pooled `|y_i| and |y_j|`
- **a21** — end-to-end epistasis evaluation for the manuscript proteins (APEX, dCasRx, huABC2)
- **a21b** — comparison of multimutant predictions from FCNN and Ridge models trained on datasets for the manuscript proteins (APEX, dCasRx, huABC2)
- **a27** — Spearman differences relative to training on the additive-like 0–20 epistasis bin, per model (Ridge, FCNN) and per protein
- **a28** — per-subset frequency of individual residue/AA substitutions across sampled epistasis data subsets
- **a29** — visualizes the d11 absorption test metrics and how model coefficients change when training on different levels of epistatic content
- **a29b** — supplementary scatterplots companion to a29
- **a30** — evaluate epistasis learning for each model, graphed as a per-subset bar grid of `r2_epsilon_centered` (bias-removed R² on predicted vs. measured epistasis residuals from d13's `per_subset.csv`)
- **a31** — predicted-vs-measured epistasis-residual scatter grid for each model
- **a32** - notebook to validate s3 workflow using ParD3 dataset as the example

---

## (s4) Synthetic data epistasis simulation

Generates synthetic protein assay datasets in log2 fold-change space — singles drawn from a fixed range, doubles built additively, then a controlled amount of Gaussian epistasis and Gaussian assay noise are added on top — sweeps various noise and epistasis levels, trains Ridge / FCNN × one-hot / indicator ensembles on each, and asks how well each model recovers the per-double epistasis residual as a function of the underlying noise and epistasis levels. The pipeline runs: generate datasets → train models → compute per-double residual metrics → analyze.

| Step | Folder | Purpose | Skippable? |
|------|--------|---------|------------|
| 1 | `s4_step1_syntheticdata_training` | Generate synthetic CSVs, train Ridge + FCNN ensembles | ❌ datasets and training cache not provided (see note below) |
| 2 | `s4_step2_dataprocessing` | Compute per-double epistasis residuals + summary metrics | ✅ summary CSV provided in `data/benchmark/training_cache`; residuals parquet not provided |
| 3 | `s4_step3_syntheticdata_analysis` | Heatmaps and residual scatter notebook | **Recommended start** for the heatmaps; the residual scatter requires re-running Step 2 with `--save-residuals` |

**Most users should jump to Step 3** and run a25 against the provided summary CSV for the three heatmaps. The fourth panel in a25 (per-double residual scatter grid) reads the parquet output of Step 2 and so requires reproducing Step 2 (which in turn requires Steps 1–2 in full, since the training cache is also not shipped).

Note on reproducibility: Step 1 is seeded, so re-running it deterministically reproduces the manuscript synthetic datasets. The CSVs and training caches are excluded from the repo only because of size.

### Training

`s4_step1_syntheticdata_training`:
- **step1** `[REQUIRED if reproducing from scratch]` — generates synthetic datasets
- **step2** `[REQUIRED if reproducing from scratch]` — trains and evaluates models with synthetic datasets

### Data processing

`s4_step2_dataprocessing`:
- **compute_epistasis_metrics_synthetic_data_simulation.py** `[SKIPPABLE — summary CSV provided; residuals parquet not]` — for every cache entry from step2, loads the prediction DataFrame and computes per-double predicted and true epistasis residuals, then aggregates the (true, predicted) residual vectors into the same family of summary metrics as s3's d13 (Pearson, Spearman, MAE, RMSE, bias, `r2_epsilon_centered`, skill-vs-additive, etc.) plus Pearson/Spearman on the held-out test mutants against the clean `property_value`.

### Analysis

`s4_step3_syntheticdata_analysis`:

- **a25** — plotting code for synthetic dataset benchmarking. from `synthetic_data_simulation.csv`, plots three Sweep-A heatmaps (`r2_epsilon_centered`, Pearson on test mutants, Spearman on test mutants). The fourth panel is a per-double residual scatter grid for the pair-wise (indicator) models on replicate 1, which requires the residuals parquet. Outputs to `figures/a25/`.
