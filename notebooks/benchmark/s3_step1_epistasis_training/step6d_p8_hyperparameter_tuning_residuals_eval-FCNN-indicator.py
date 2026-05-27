# Evaluate FCNN models (indicator encoding) on the epistatic-filtered subsets,
# predicting on the train+val variants (instead of the held-out test set) for
# epistatic-residuals analysis. Uses the per-subset hyperparameter
# configurations extracted by
# `step4_p8_hyperparameter_tuning_extract_best_models-FCNN.ipynb`.
#
# For each subset the script trains:
#   - an FCNN ensemble (indicator features fit per fold, HP-tuned)
#
# Per-fold predictions on the train+val mutants are written to a separate
# TrainingCache rooted at `p8_hyperparameter_tuning_for_epistatic_residuals`.
# The cache keys themselves match step5d; only the cache root differs, so the
# FCNN checkpoints produced under `p8_hyperparameter_tuning` are reused (no
# retraining). Subsets with all fold keys already present are skipped.
# Ridge-indicator baselines are evaluated separately in step6c.
# Mirrors step6b but with indicator features.

from pathlib import Path
import argparse
import os
import sys

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.append(str(SCRIPT_DIR))

from multievolve.utils import receive_dataset_vars, retrieve_wt_file
from multievolve.utils.benchmark_utils import TrainingCache

from multievolve.utils.epistasis_workflow_utils import (
    P8_FOLDS_PER_SUBSET,
    P8_TUNED_FCN_INDICATOR_PREFIX_TO_CACHE_NAME,
    P8_TUNED_FCN_INDICATOR_PREFIX_TO_ENCODING,
    build_mutload_splitter_with_folds,
    build_mutload_trainval_df,
    build_p8_cache_keys,
    build_test_prediction_df,
    coalesce_subset_replicate,
    load_fcn_config_for_subset,
    prediction_split_to_cache_df,
    train_fcn_indicator_ensemble_from_folds,
)


STEP1_NOTEBOOK_STEM = "step1_generate_epistatic_filtered_subsets"
HP_TUNE_CACHE_DIR_NAME = "p8_hyperparameter_tuning"
RESIDUALS_CACHE_DIR_NAME = "p8_hyperparameter_tuning_for_epistatic_residuals"

FCN_TRAINERS = {
    "fcn_indicator": train_fcn_indicator_ensemble_from_folds,
}
FCN_CONFIG_FEATURE = {
    "fcn_indicator": "indicator",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate FCNN models (indicator) on epistasis-filtered subsets, predicting on train+val variants for residuals.",
    )
    parser.add_argument(
        "dataset_index",
        nargs="?",
        type=int,
        help="Dataset index in data/benchmark/dataset_summary.csv. If omitted, run all datasets present in the step 1 summary.",
    )
    return parser.parse_args()


def load_step1_subset_summary(step1_output_dir):
    summary_path = step1_output_dir / "all_datasets_dataset_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(
            "Could not find the step 1 subset summary. "
            f"Expected: {summary_path}"
        )

    subset_summary_df = pd.read_csv(summary_path)
    if subset_summary_df.empty:
        raise ValueError(f"Step 1 subset summary is empty: {summary_path}")

    required_columns = {
        "dataset_index",
        "dataset_name",
        "bin_idx",
        "subset_slug",
        "csv_path",
        "lower_pct",
        "upper_pct",
        "percentile_bin",
        "is_negative_control",
        "control_type",
        "control_replicate",
    }
    missing_columns = required_columns.difference(set(subset_summary_df.columns))
    if missing_columns:
        raise ValueError(
            "Step 1 subset summary is missing required columns: "
            f"{sorted(list(missing_columns))}"
        )

    return subset_summary_df


def load_tuned_training_configs(main_dir):
    train_configs_path = main_dir / "training_cache" / "multievolve" / HP_TUNE_CACHE_DIR_NAME / "train_configs.csv"
    if not train_configs_path.exists():
        raise FileNotFoundError(
            "Could not find the per-subset HP-tuning train_configs.csv. "
            f"Expected: {train_configs_path}. "
            "Run step4_p8_hyperparameter_tuning_extract_best_models-FCNN.ipynb first."
        )
    return pd.read_csv(train_configs_path)


def build_fold_keys(dataset_name, row, encoding, cache_model_full_name, subset_replicate, training_config):
    return [
        build_p8_cache_keys(
            dataset_name=dataset_name,
            model=cache_model_full_name,
            control_type=row.control_type,
            percentile_bin=row.percentile_bin,
            bin_idx=int(row.bin_idx),
            control_replicate=subset_replicate,
            replicate=fold_idx + 1,
            encoding=encoding,
            train_max_mut_load=training_config["max_train_muts"],
        )
        for fold_idx in range(P8_FOLDS_PER_SUBSET)
    ]


def run_dataset(
    dataset_index,
    target_row,
    dataset_subset_df,
    seq_dir,
    training_config,
    tuned_training_configs,
    caches,
):
    dataset_name, _, sequence = receive_dataset_vars(target_row)
    unique_names = dataset_subset_df["dataset_name"].dropna().unique().tolist()
    if unique_names != [dataset_name]:
        raise ValueError(
            f"Step 1 subset summary mismatch for dataset_index={dataset_index}: "
            f"expected '{dataset_name}', found {unique_names}"
        )

    print(f"Running dataset {dataset_index}: {dataset_name}")
    wt_file = retrieve_wt_file(dataset_name, str(seq_dir), sequence)

    sort_columns = ["bin_idx"]
    if "control_replicate" in dataset_subset_df.columns:
        sort_columns.append("control_replicate")
    if "matching_replicate" in dataset_subset_df.columns:
        sort_columns.append("matching_replicate")
    sort_columns.append("subset_slug")
    dataset_subset_df = dataset_subset_df.sort_values(sort_columns).reset_index(drop=True)

    for row in dataset_subset_df.itertuples(index=False):
        dataset_path = Path(row.csv_path)
        subset_slug = row.subset_slug
        bin_idx = int(row.bin_idx)

        if not dataset_path.exists():
            raise FileNotFoundError(f"Missing step 1 subset CSV: {dataset_path}")

        subset_replicate = coalesce_subset_replicate(
            getattr(row, "control_replicate", None),
            getattr(row, "matching_replicate", None),
        )

        missing_by_prefix = {}
        keys_by_prefix = {}
        for model_prefix, cache_model_name in P8_TUNED_FCN_INDICATOR_PREFIX_TO_CACHE_NAME.items():
            encoding = P8_TUNED_FCN_INDICATOR_PREFIX_TO_ENCODING[model_prefix]
            cache_model_full_name = f"{cache_model_name}_{encoding}"
            fold_keys = build_fold_keys(
                dataset_name=dataset_name,
                row=row,
                encoding=encoding,
                cache_model_full_name=cache_model_full_name,
                subset_replicate=subset_replicate,
                training_config=training_config,
            )
            keys_by_prefix[model_prefix] = fold_keys
            missing = [i for i, keys in enumerate(fold_keys) if caches[encoding].get(keys) is None]
            if missing:
                missing_by_prefix[model_prefix] = missing

        if not missing_by_prefix:
            print(f"  Subset {subset_slug} (bin_idx={bin_idx}): all fold keys cached, skipping")
            continue

        print(f"  Predicting train+val for subset {subset_slug} (bin_idx={bin_idx}); missing: {missing_by_prefix}")

        # Point at the HP-tuning model cache directory so the FCNN checkpoints
        # produced during HP tuning are reused here when the selected
        # configuration matches.
        protein_name = os.path.join(
            f"benchmark/multievolve/{HP_TUNE_CACHE_DIR_NAME}",
            f"{dataset_name}_epistasis_{subset_slug}",
        )

        splitter, folds, _ = build_mutload_splitter_with_folds(
            protein_name=protein_name,
            training_dataset_fname=str(dataset_path),
            wt_file=wt_file,
            training_config=training_config,
        )

        trainval_prediction_base_df = build_mutload_trainval_df(splitter)
        trainval_prediction_base_df["epistasis_bin_idx"] = bin_idx
        trainval_prediction_base_df["epistasis_lower_pct"] = row.lower_pct
        trainval_prediction_base_df["epistasis_upper_pct"] = row.upper_pct

        for model_prefix, missing_folds in missing_by_prefix.items():
            encoding = P8_TUNED_FCN_INDICATOR_PREFIX_TO_ENCODING[model_prefix]
            fcn_config = load_fcn_config_for_subset(
                tuned_training_configs,
                dataset_name=dataset_name,
                subset_slug=subset_slug,
                feature=FCN_CONFIG_FEATURE[model_prefix],
            )
            trainer = FCN_TRAINERS[model_prefix]
            result = trainer(
                protein_name=protein_name,
                folds=folds,
                training_config=training_config,
                fcn_config=fcn_config,
            )

            prediction_df = build_test_prediction_df(
                trainval_prediction_base_df,
                result["models"],
                model_name=model_prefix,
                batch_size=training_config["prediction_batch_size"],
            )

            for fold_idx in missing_folds:
                cache_df = prediction_split_to_cache_df(prediction_df, model_prefix, fold_idx)
                caches[encoding].set(keys_by_prefix[model_prefix][fold_idx], cache_df)


def main():
    args = parse_args()

    main_dir = REPO_ROOT / "data" / "benchmark"
    seq_dir = main_dir / "sequences"
    epistasis_subset_dir = main_dir / "epistasis_subsets"
    step1_output_dir = epistasis_subset_dir / STEP1_NOTEBOOK_STEM

    summary = pd.read_csv(main_dir / "dataset_summary.csv")
    subset_summary_df = load_step1_subset_summary(step1_output_dir)
    tuned_training_configs = load_tuned_training_configs(main_dir)

    training_config = {
        "csv_has_header": True,
        "splitter_use_cache": True,
        "featurizer_use_cache": False,
        "model_use_cache": True,
        "scale_targets": True,
        "val_split": 0.15,
        "k_folds": 5,
        "max_train_muts": 2,
        "min_test_muts": 3,
        "prediction_batch_size": 50000,
    }

    residuals_cache_root = main_dir / "training_cache" / "multievolve" / RESIDUALS_CACHE_DIR_NAME
    encodings_in_use = set(P8_TUNED_FCN_INDICATOR_PREFIX_TO_ENCODING.values())
    caches = {encoding: TrainingCache(residuals_cache_root / encoding) for encoding in encodings_in_use}

    dataset_indices_available = sorted(subset_summary_df["dataset_index"].dropna().astype(int).unique().tolist())
    if args.dataset_index is not None:
        if args.dataset_index not in dataset_indices_available:
            raise IndexError(
                f"dataset_index {args.dataset_index} is not present in the step 1 subset summary. "
                f"Available indices: {dataset_indices_available}"
            )
        dataset_indices_to_run = [args.dataset_index]
    else:
        dataset_indices_to_run = dataset_indices_available

    for dataset_index in dataset_indices_to_run:
        target_row = summary.iloc[dataset_index].copy()
        dataset_name, _, _ = receive_dataset_vars(target_row)
        dataset_subset_df = subset_summary_df[subset_summary_df["dataset_index"] == dataset_index].copy()

        try:
            run_dataset(
                dataset_index=dataset_index,
                target_row=target_row,
                dataset_subset_df=dataset_subset_df,
                seq_dir=seq_dir,
                training_config=training_config,
                tuned_training_configs=tuned_training_configs,
                caches=caches,
            )
        except Exception as exc:
            print(f"Failed dataset {dataset_index}: {dataset_name} -> {exc}")


if __name__ == "__main__":
    main()
