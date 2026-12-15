# %% [markdown]
# # Locate the .pth files for the best FCNN HP-tuning configs
#
# Run this AFTER `step4_p8_hyperparameter_tuning_extract_best_models-FCNN.py`. That step
# writes `train_configs.csv`; this step turns each (dataset, subset, encoding) row into
# the per-fold cached `.pth` checkpoint that the HP-tuning runs produced.
#
# The HP-tuning runs were sharded across VMs and the cached checkpoints can live
# either under the in-repo `proteins/benchmark/multievolve/p8_hyperparameter_tuning/...`
# tree that `Fcn.model_path` would normally resolve to, OR under the
# `<PATH_TO_P8_OPT>/...` mirror.
# `SEARCH_ROOTS` below lists both; each pattern is checked in order and the first hit
# wins (the matched root is recorded in the output).
#
# Output: `model_paths.csv` next to `train_configs.csv`, with one row per (subset,
# encoding, fold) and a `model_path` column. Missing checkpoints are flagged in the
# `status` column.

# %%
from pathlib import Path
import glob
import os
import shutil

import pandas as pd

CACHE_DIR_NAME = "p8_hyperparameter_tuning"
OPT_DIR_NAME = "p8_opt"
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]

# Search roots, in priority order. Each entry is the directory that contains
# `<dataset>_epistasis_<subset>/model_cache/...` subtrees.
SEARCH_ROOTS = [
    str(REPO_ROOT / "proteins" / "benchmark" / "multievolve" / CACHE_DIR_NAME),
    f"<PATH_TO_P8_OPT>",
]

# Where each found .pth gets copied to. The relative subpath under
# `<root>/<CACHE_DIR_NAME>/` is preserved; only the cache-dir segment is renamed
# to `<OPT_DIR_NAME>`.
OPT_DEST_ROOT = str(REPO_ROOT / "proteins" / "benchmark" / "multievolve" / OPT_DIR_NAME)
FOLDS_PER_SUBSET = 5
OPTIMIZER = "adam"
MODEL_NAME = "fcn"
# Split params used by the HP-tuning runs (see step5 training_config).
MAX_TRAIN_MUTS = 2
MIN_TEST_MUTS = 3
Y_SCALING_TAG = "y_scaled"

# %%
MAIN_DIR = REPO_ROOT / "data" / "benchmark"
TRAIN_CONFIGS_PATH = MAIN_DIR / "training_cache" / "multievolve" / CACHE_DIR_NAME / "train_configs.csv"
OUTPUT_PATH = TRAIN_CONFIGS_PATH.parent / "model_paths.csv"


def build_nn_arch(layer_size: int, num_layers: int) -> str:
    return "-".join([str(layer_size)] * num_layers)


def format_lr(value) -> str:
    # W&B logs the learning_rate config as a float; the cached filename uses str(float).
    return str(float(value))


def format_batch_size(value) -> str:
    return str(int(value))


def build_pth_glob(search_root: str, dataset_name: str, subset_slug: str,
                   feature: str, nn_arch: str, lr_str: str, bs_str: str,
                   fold: int) -> str:
    protein_dir = f"{dataset_name}_epistasis_{subset_slug}"
    # The middle "{train}-{val}-{test}" segment of the split_name varies per dataset
    # (it depends on the relative mut-load counts), so glob it.
    split_glob = (
        f"split_by_muts-{MAX_TRAIN_MUTS}-{MIN_TEST_MUTS}_*-{Y_SCALING_TAG}_iter{fold}"
    )
    filename = (
        f"{split_glob} __ {feature} __ {MODEL_NAME} __ {nn_arch} __ "
        f"{lr_str} __ {bs_str} __ {OPTIMIZER}.pth"
    )
    return os.path.join(
        search_root,
        protein_dir,
        "model_cache",
        protein_dir,
        "objects",
        filename,
    )


def find_pth_for_config(dataset_name: str, subset_slug: str, feature: str,
                        nn_arch: str, lr_str: str, bs_str: str, fold: int):
    """Try each SEARCH_ROOTS in order; return (matches, pattern, search_root_used)."""
    patterns_tried = []
    for search_root in SEARCH_ROOTS:
        pattern = build_pth_glob(
            search_root=search_root,
            dataset_name=dataset_name,
            subset_slug=subset_slug,
            feature=feature,
            nn_arch=nn_arch,
            lr_str=lr_str,
            bs_str=bs_str,
            fold=fold,
        )
        patterns_tried.append(pattern)
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches, pattern, search_root
    # No hits anywhere; return the last pattern for diagnostics.
    return [], patterns_tried[-1], ""


def opt_destination_for(model_path: str, search_root_used: str) -> str:
    """Mirror `model_path` under OPT_DEST_ROOT, preserving the subpath below the
    matched search root and renaming the cache-dir segment to OPT_DIR_NAME.
    """
    rel = os.path.relpath(model_path, search_root_used)
    return os.path.join(OPT_DEST_ROOT, rel)


# %%
if not TRAIN_CONFIGS_PATH.exists():
    raise FileNotFoundError(
        f"train_configs.csv not found at {TRAIN_CONFIGS_PATH}. "
        "Run step4 first."
    )

train_configs = pd.read_csv(TRAIN_CONFIGS_PATH)

required_cols = {
    "DMS_id", "subset_slug", "Feature",
    "layer_size", "num_layers", "learning_rate", "batch_size",
}
missing = required_cols.difference(train_configs.columns)
if missing:
    raise ValueError(f"train_configs.csv missing required columns: {sorted(missing)}")

# %%
records = []
n_found = 0
n_missing = 0
n_ambiguous = 0
n_copied = 0
n_already_present = 0

for row in train_configs.itertuples(index=False):
    nn_arch = build_nn_arch(int(row.layer_size), int(row.num_layers))
    lr_str = format_lr(row.learning_rate)
    bs_str = format_batch_size(row.batch_size)

    for fold in range(FOLDS_PER_SUBSET):
        matches, pattern, search_root_used = find_pth_for_config(
            dataset_name=row.DMS_id,
            subset_slug=row.subset_slug,
            feature=row.Feature,
            nn_arch=nn_arch,
            lr_str=lr_str,
            bs_str=bs_str,
            fold=fold,
        )

        if len(matches) == 1:
            status = "found"
            model_path = matches[0]
            n_found += 1
        elif len(matches) == 0:
            status = "missing"
            model_path = ""
            n_missing += 1
        else:
            status = f"ambiguous({len(matches)})"
            model_path = matches[0]
            n_ambiguous += 1

        # Copy the resolved checkpoint into the p8_opt mirror.
        opt_path = ""
        copy_status = "not_copied"
        if model_path:
            opt_path = opt_destination_for(model_path, search_root_used)
            os.makedirs(os.path.dirname(opt_path), exist_ok=True)
            if os.path.exists(opt_path):
                copy_status = "already_present"
                n_already_present += 1
            else:
                shutil.copy2(model_path, opt_path)
                copy_status = "copied"
                n_copied += 1

        records.append({
            "DMS_id": row.DMS_id,
            "subset_slug": row.subset_slug,
            "Feature": row.Feature,
            "fold": fold,
            "layer_size": int(row.layer_size),
            "num_layers": int(row.num_layers),
            "learning_rate": float(row.learning_rate),
            "batch_size": int(row.batch_size),
            "model_path": model_path,
            "opt_path": opt_path,
            "copy_status": copy_status,
            "search_root": search_root_used,
            "search_pattern": pattern,
            "status": status,
            "n_matches": len(matches),
        })

paths_df = pd.DataFrame(records)
paths_df.to_csv(OUTPUT_PATH, index=False)

print(f"Found:           {n_found}")
print(f"Missing:         {n_missing}")
print(f"Ambiguous:       {n_ambiguous}")
print(f"Copied:          {n_copied}")
print(f"Already present: {n_already_present}")
print(f"Opt mirror dest: {OPT_DEST_ROOT}")
print(f"Wrote {len(paths_df)} rows -> {OUTPUT_PATH}")

# %%
if n_missing:
    missing_df = paths_df[paths_df["status"] == "missing"]
    print("\nFirst 10 missing entries:")
    print(missing_df.head(10).to_string(index=False))
