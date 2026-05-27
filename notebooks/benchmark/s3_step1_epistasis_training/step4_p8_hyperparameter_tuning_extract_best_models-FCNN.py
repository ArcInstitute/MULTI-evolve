# %% [markdown]
# # Extract best FCNN hyperparameter configs for the epistatic-filtered subsets
#
# This notebook aggregates the W&B sweeps produced by `step2_p8_hyperparameter_tuning_train-FCNN-onehot.py`, picks the best hyperparameter configuration per `(dataset, subset, encoding)` based on the highest cross-fold mean validation **Spearman correlation** (`Spearman - Val`), and writes a training-config CSV that the eval step (`step5_p8_hyperparameter_tuning_eval-FCNN.py`) consumes.
#
# Even though the HP-tuning scripts run with `run_eval=False` (skipping full test evaluation), `log_val_metrics` is still called at the end of each fold, so `Spearman - Val` is logged to the W&B summary alongside `Train Loss` and `Val Loss`. We rank configs by the per-fold mean `Spearman - Val` (descending).
# 
# **Update `dataset_indexes`, `encodings`, and `wandb_entity` below before running.**

# %%
# Datasets and encodings to extract from this VM shard.
dataset_indexes = [0, 2, 3, 4, 5, 8, 11]

# Encodings to extract. Keys are passed as the W&B project suffix in the HP-tuning scripts;
# values are the corresponding featurizer.name strings logged in each W&B run summary.
encodings = {
    "onehot": "onehot",
    "indicator": "indicator",
}

# Replace with your W&B entity name.
wandb_entity = "<WANDB_ENTITY>"

# %%
import os
from pathlib import Path

import numpy as np
import pandas as pd
import wandb

from multievolve.utils import receive_dataset_vars

api = wandb.Api()

# %%
cache_dir = "p8_hyperparameter_tuning"
main_dir = "../../../data/benchmark/"
epistasis_subset_dir = os.path.join(main_dir, "epistasis_subsets/")
step1_output_dir = os.path.join(epistasis_subset_dir, "step1_generate_epistatic_filtered_subsets/")
training_cache_dir = os.path.join(main_dir, f"training_cache/multievolve/{cache_dir}/")
Path(training_cache_dir).mkdir(parents=True, exist_ok=True)

summary = pd.read_csv(os.path.join(main_dir, "dataset_summary.csv"))
subset_summary = pd.read_csv(os.path.join(step1_output_dir, "all_datasets_dataset_summary.csv"))

summary = summary.iloc[dataset_indexes, :]
summary

# %%
def fetch_runs_for_project(project_name):
    """Fetch all W&B runs from a single sweep project, returning a dataframe.

    Returns an empty DataFrame if the project does not exist or contains no runs.
    """
    try:
        runs = api.runs(f"{wandb_entity}/{project_name}")
        runs = list(runs)
    except Exception as exc:
        print(f"  Skipping {project_name}: {exc}")
        return pd.DataFrame()

    if not runs:
        return pd.DataFrame()

    summary_keys = set()
    config_keys = set()
    for run in runs:
        summary_keys.update(
            key for key in run.summary._json_dict.keys()
            if not key.startswith("_") and key != "Plot"
        )
        config_keys.update(run.config.keys())

    summary_keys = sorted(summary_keys)
    config_keys = sorted(config_keys)

    rows = []
    for run in runs:
        row = {}
        for key in summary_keys:
            value = run.summary._json_dict.get(key)
            row[key] = value if value is not None else np.inf
        for key in config_keys:
            row[key] = run.config.get(key)
        row["name"] = run.name
        rows.append(row)

    return pd.DataFrame(rows)


def best_config_for_subset(runs_df, dataset_name, subset_slug, expected_feature):
    """Pick the HP config with the highest cross-fold mean Spearman - Val for a (dataset, subset, encoding)."""
    if runs_df.empty:
        return None

    df = runs_df.copy()

    required_cols = ("Split Method", "Spearman - Val")
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        print(f"  {dataset_name} / {subset_slug}: missing columns {missing}; skipping.")
        return None

    df = df[df["Split Method"].apply(lambda x: isinstance(x, str))]
    if df.empty:
        return None

    df = df[df["Feature"] == expected_feature].copy()
    if df.empty:
        return None

    # `Spearman - Val` is filled with np.inf when missing (see fetch_runs_for_project);
    # drop those so they don't pollute the mean / win the argmax.
    df = df[np.isfinite(pd.to_numeric(df["Spearman - Val"], errors="coerce"))]
    if df.empty:
        print(f"  {dataset_name} / {subset_slug}: no runs with finite 'Spearman - Val'; skipping.")
        return None

    df["Training Load"] = df["Split Method"].apply(lambda x: int(x.split("-")[1]))
    df["Fold"] = df["Split Method"].apply(lambda x: int(x[-1]))

    metric_cols = [c for c in ["Train Loss", "Val Loss", "Spearman - Val"] if c in df.columns]
    grouping_cols = ["Feature", "Training Load", "layer_size", "num_layers", "learning_rate", "batch_size"]
    grouped = (
        df.groupby(grouping_cols, dropna=False)[metric_cols]
        .mean()
        .reset_index()
    )

    grouped["DMS_id"] = dataset_name
    grouped["subset_slug"] = subset_slug

    best = grouped.sort_values("Spearman - Val", ascending=False).head(1).copy()
    return best, grouped

# %%
best_config_records = []
all_config_records = []

for index, row in summary.iterrows():
    dataset_name, _, _ = receive_dataset_vars(row)
    print(f"Processing dataset_index={index}: {dataset_name}")

    dataset_subsets = subset_summary[subset_summary["dataset_name"] == dataset_name]
    subset_slugs = dataset_subsets["subset_slug"].drop_duplicates().tolist()
    if not subset_slugs:
        print(f"  No subsets in step 1 summary for {dataset_name}; skipping.")
        continue

    for subset_slug in subset_slugs:
        print("processing", subset_slug)
        for encoding_key, encoding_label in encodings.items():
            project_name = f"{dataset_name}_{subset_slug}_{cache_dir}_{encoding_key}_v3"
            runs_df = fetch_runs_for_project(project_name)
            if runs_df.empty:
                continue

            result = best_config_for_subset(runs_df, dataset_name, subset_slug, encoding_label)
            if result is None:
                continue
            best, grouped = result
            best_config_records.append(best)
            all_config_records.append(grouped)

training_configs = (
    pd.concat(best_config_records, ignore_index=True) if best_config_records else pd.DataFrame()
)
all_configs_df = (
    pd.concat(all_config_records, ignore_index=True) if all_config_records else pd.DataFrame()
)

# Reorder so DMS_id / subset_slug / Feature are the first columns.
if not training_configs.empty:
    front_cols = [c for c in ["DMS_id", "subset_slug", "Feature", "Training Load"] if c in training_configs.columns]
    other_cols = [c for c in training_configs.columns if c not in front_cols]
    training_configs = training_configs[front_cols + other_cols]

training_configs

# %%
train_configs_path = os.path.join(training_cache_dir, "train_configs.csv")
all_configs_path = os.path.join(training_cache_dir, "all_train_configs.csv")

training_configs.to_csv(train_configs_path, index=False)
all_configs_df.to_csv(all_configs_path, index=False)
print(f"Saved best per-subset configs -> {train_configs_path}")
print(f"Saved all per-subset configs  -> {all_configs_path}")

# %%



