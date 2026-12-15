from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
import scipy.stats as ss
from sklearn.preprocessing import MinMaxScaler

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from multievolve.utils import preprocess_dataset, receive_dataset_vars, retrieve_wt_file
from multievolve.utils.benchmark_utils import TrainingCache
from multievolve.utils.epistasis_workflow_utils import coalesce_subset_replicate


DATA_PROCESSING_ID = "d8"
# Cache is produced by notebooks/benchmark/s3_step1_epistasis_training/
# step5a_p8_hyperparameter_tuning_eval-Ridge.py, step5b_p8_hyperparameter_tuning_eval-FCNN.py,
# step5c_p8_hyperparameter_tuning_eval-Ridge-indicator.py, and
# step5d_p8_hyperparameter_tuning_eval-FCNN-indicator.py.
# Per-subset metadata is read from the step1 all-datasets summary.
MASTER_CACHE_DIR = "p8_hyperparameter_tuning"
METHOD_NAME = "MULTI-evolve"
ENCODINGS = ("onehot", "indicator")
TARGET_TRAIN_MAX_MUT_LOAD = 2
DEFAULT_WORKERS = 32
STEP1_NOTEBOOK_STEM = "step1_generate_epistatic_filtered_subsets"

MAIN_DIR = REPO_ROOT / "data" / "benchmark"
SEQ_DIR = MAIN_DIR / "sequences"
DATASETS_DIR = MAIN_DIR / "datasets"
CACHE_ROOT = MAIN_DIR / "training_cache" / "multievolve" / MASTER_CACHE_DIR
STEP1_OUTPUT_DIR = MAIN_DIR / "epistasis_subsets" / STEP1_NOTEBOOK_STEM
EXPORT_PATH = MAIN_DIR / "training_cache" / f"index_processed_{DATA_PROCESSING_ID}_combined_methods_p8_epistasis.csv"

METHOD_RENAME_DICT = {
    "MULTI-evolve": "MULTI-evolve",
}

DATASET_RENAME_DICT = {
    "CAPSD_AAV2S_Sinai_2021": "AAV2 VP1",
    "D7PM05_CLYGR_Somermeyer_2022": "cgreGFP",
    "F7YBW8_MESOW_Aakre_2015": "ParD3",
    "GFP_AEQVI_Sarkisyan_2016": "avGFP",
    "HIS7_YEAST_Pokusaeva_2019": "IGP dehydratase",
    "PHOT_CHLRE_Chen_2023": "Phototropin",
    "Q6WV13_9MAXI_Somermeyer_2022": "ppluGFP2",
    "Q8WTC7_9CNID_Somermeyer_2022": "amacGFP",
    "SPG1_STRSG_Wu_2016": "GB1",
    "Q65J43_BACLD_g4_Thomas_2025": "NucB",
    "TRPB1_THEMA_Tm9D8_Johnston_2024": "TrpB",
    "VH14_Li_2023": "scFv",
}

GROUPING_VALUES = [
    "method",
    "dataset_name",
    "encoding",
    "model",
    "dataset_type",
    "percentile_bin",
    "bin_idx",
    "control_replicate",
    "train_max_mut_load",
    "training_rounds",
]

METADATA_COLUMNS = [
    "subset_slug",
    "lower_pct",
    "upper_pct",
    "is_negative_control",
    "matching_replicate",
    "matching_reference_source",
    "matching_reference_label",
    "matching_n_strata",
    "matching_target_total_doubles",
    "matching_reference_target_total_doubles",
    "matching_effective_target_total_doubles",
    "matching_anchor_percentile_bin",
    "matching_anchor_replicate",
    "matching_sampled_total_doubles",
    "matching_total_deficit",
    "matching_lower_bound",
    "matching_upper_bound",
    "n_singles",
    "n_doubles_neg",
    "n_doubles_pos",
    "n_doubles_total",
    "training_size",
    "heldout_test_size",
    "n_total_rows",
]

METRIC_COLUMNS = [
    "top_3_mean", "top_5_mean", "top_10_mean",
    "top_3_min", "top_5_min", "top_10_min",
    "top_3_max", "top_5_max", "top_10_max",
    "top_3_fraction_active", "top_5_fraction_active", "top_10_fraction_active",
    "top_3_fraction_active_80th", "top_5_fraction_active_80th", "top_10_fraction_active_80th",
    "top_3_fraction_active_90th", "top_5_fraction_active_90th", "top_10_fraction_active_90th",
    "top_3_fraction_active_95th", "top_5_fraction_active_95th", "top_10_fraction_active_95th",
    "top_3_fraction_active_99th", "top_5_fraction_active_99th", "top_10_fraction_active_99th",
    "spearman_r",
    "pearson_r",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Process p8 TrainingCache into a fold-averaged metrics CSV.")
    parser.add_argument(
        "--dataset-index",
        type=int,
        default=None,
        help="Restrict processing to a single dataset_index (smoke-test mode).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Process pool workers (default: {DEFAULT_WORKERS}).",
    )
    parser.add_argument(
        "--export-path",
        type=Path,
        default=EXPORT_PATH,
        help=f"Output CSV path (default: {EXPORT_PATH}).",
    )
    return parser.parse_args()


def load_indexes():
    indexes = []
    for encoding in ENCODINGS:
        cache_dir = CACHE_ROOT / encoding
        if not cache_dir.exists():
            print(f"  Cache directory missing, skipping: {cache_dir}")
            continue
        cache = TrainingCache(str(cache_dir))
        if cache.index.empty:
            continue
        indexes.append(cache.index)

    if not indexes:
        raise ValueError(f"No p8 cache indexes found under {CACHE_ROOT}")

    indexes = pd.concat(indexes, ignore_index=True)
    indexes = indexes[indexes["train_max_mut_load"].eq(TARGET_TRAIN_MAX_MUT_LOAD)].copy()
    indexes.reset_index(drop=True, inplace=True)
    print(f"Loaded {len(indexes)} cache rows across encodings {ENCODINGS}")
    return indexes


def build_cutoff_values(dataset_names):
    summary = pd.read_csv(MAIN_DIR / "dataset_summary.csv")
    values = []
    for _, row in summary.iterrows():
        dataset_name, dataset_fname, sequence = receive_dataset_vars(row)
        if dataset_name not in dataset_names:
            continue
        retrieve_wt_file(dataset_name, str(SEQ_DIR), sequence)
        _, working_df_head_valid = preprocess_dataset(dataset_fname, str(DATASETS_DIR), stringency="singles")
        quantiles = working_df_head_valid["DMS_score"].quantile([0.8, 0.9, 0.95, 0.99]).values
        values.append([dataset_name, *quantiles])

    cutoff_values_df = pd.DataFrame(values, columns=["dataset_name", "80th", "90th", "95th", "99th"])
    return cutoff_values_df


def load_metadata():
    summary_path = STEP1_OUTPUT_DIR / "all_datasets_dataset_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Could not find step 1 subset summary: {summary_path}")

    metadata = pd.read_csv(summary_path)

    metadata["control_replicate_join"] = [
        coalesce_subset_replicate(cr, mr)
        for cr, mr in zip(metadata.get("control_replicate"), metadata.get("matching_replicate"))
    ]
    metadata["bin_idx"] = metadata["bin_idx"].astype(int)

    keep_cols = ["dataset_name", "bin_idx", "control_replicate_join"] + [c for c in METADATA_COLUMNS if c in metadata.columns]
    metadata = metadata[keep_cols].drop_duplicates(subset=["dataset_name", "bin_idx", "control_replicate_join"])
    return metadata


def build_grouped_indexes(indexes):
    grouping = [c for c in GROUPING_VALUES if c in indexes.columns]
    grouped = indexes.groupby(grouping, dropna=False, as_index=False).first()

    path_groups = (
        indexes.groupby(grouping, dropna=False)["path"]
        .agg(list)
        .reset_index(name="replicate_paths")
    )
    if "replicate" in indexes.columns:
        replicate_counts = (
            indexes.groupby(grouping, dropna=False)["replicate"]
            .nunique()
            .reset_index(name="replicate_count")
        )
    else:
        replicate_counts = path_groups.copy()
        replicate_counts["replicate_count"] = replicate_counts["replicate_paths"].apply(len)
        replicate_counts = replicate_counts.drop(columns=["replicate_paths"])

    grouped = grouped.merge(path_groups, on=grouping, how="left")
    grouped = grouped.merge(replicate_counts, on=grouping, how="left")

    print(f"Original cache rows: {len(indexes)}; fold-averaged groups: {len(grouped)}")
    return grouped


def average_predictions_across_replicates(replicate_paths):
    replicate_results = []
    for path in replicate_paths:
        test_result = pd.read_pickle(path)
        static_columns = [col for col in ["DMS_score", "DMS_score_bin"] if col in test_result.columns]
        test_result = test_result[["mutant", *static_columns, "activity"]].copy()
        test_result["activity"] = pd.to_numeric(test_result["activity"], errors="coerce")
        replicate_results.append(test_result)

    if not replicate_results:
        return pd.DataFrame(columns=["mutant", "DMS_score", "DMS_score_bin", "activity"])

    combined = pd.concat(replicate_results, ignore_index=True)
    agg_dict = {"activity": "mean"}
    for col in ["DMS_score", "DMS_score_bin"]:
        if col in combined.columns:
            agg_dict[col] = "first"

    averaged = combined.groupby("mutant", as_index=False).agg(agg_dict)
    averaged.dropna(subset=["activity"], inplace=True)
    return averaged


def retrieve_metrics(test_result, test_max_mut_load):
    if len(test_result) <= 1:
        return {col: None for col in METRIC_COLUMNS}

    y_true = test_result["DMS_score_scaled"].values
    y_pred = test_result["activity"].values

    nominated_top_3 = []
    nominated_top_5 = []
    nominated_top_10 = []
    for mut_load in range(int(test_max_mut_load), test_result["num_mutations"].max() + 1):
        subset = test_result[test_result["num_mutations"] == mut_load].copy()
        if len(subset) >= 30:
            nominated_top_3.append(subset.sort_values(by="activity", ascending=False).head(3))
            nominated_top_5.append(subset.sort_values(by="activity", ascending=False).head(5))
            nominated_top_10.append(subset.sort_values(by="activity", ascending=False).head(10))

    metric_values = {}
    for prefix, nominated_ls in zip(["top_3", "top_5", "top_10"], [nominated_top_3, nominated_top_5, nominated_top_10]):
        if nominated_ls:
            nominated = pd.concat(nominated_ls)
            metric_values[f"{prefix}_mean"] = nominated["DMS_score_scaled"].mean()
            metric_values[f"{prefix}_min"] = nominated["DMS_score_scaled"].min()
            metric_values[f"{prefix}_max"] = nominated["DMS_score_scaled"].max()
            metric_values[f"{prefix}_fraction_active"] = nominated["DMS_score_bin"].sum() / len(nominated)
            metric_values[f"{prefix}_fraction_active_80th"] = nominated["DMS_score_bin_80th"].sum() / len(nominated)
            metric_values[f"{prefix}_fraction_active_90th"] = nominated["DMS_score_bin_90th"].sum() / len(nominated)
            metric_values[f"{prefix}_fraction_active_95th"] = nominated["DMS_score_bin_95th"].sum() / len(nominated)
            metric_values[f"{prefix}_fraction_active_99th"] = nominated["DMS_score_bin_99th"].sum() / len(nominated)
        else:
            for suffix in ["mean", "min", "max", "fraction_active", "fraction_active_80th",
                           "fraction_active_90th", "fraction_active_95th", "fraction_active_99th"]:
                metric_values[f"{prefix}_{suffix}"] = None

    metric_values["spearman_r"] = ss.spearmanr(y_true, y_pred).correlation
    metric_values["pearson_r"] = ss.pearsonr(y_true, y_pred).correlation
    return metric_values


def prepare_test_result(test_result, dataset_name, cutoff_values_df):
    test_result = test_result.copy()
    if len(test_result) > 0:
        scaler = MinMaxScaler()
        test_result["DMS_score_scaled"] = scaler.fit_transform(np.array(test_result["DMS_score"]).reshape(-1, 1))
    else:
        test_result["DMS_score_scaled"] = pd.Series(dtype=float)

    cutoff_row = cutoff_values_df[cutoff_values_df["dataset_name"] == dataset_name]
    if cutoff_row.empty:
        raise KeyError(f"No DMS quantile cutoffs found for dataset_name={dataset_name!r}")
    value_80th = cutoff_row["80th"].values[0]
    value_90th = cutoff_row["90th"].values[0]
    value_95th = cutoff_row["95th"].values[0]
    value_99th = cutoff_row["99th"].values[0]

    test_result["DMS_score_bin_80th"] = (test_result["DMS_score"] >= value_80th).astype(int)
    test_result["DMS_score_bin_90th"] = (test_result["DMS_score"] >= value_90th).astype(int)
    test_result["DMS_score_bin_95th"] = (test_result["DMS_score"] >= value_95th).astype(int)
    test_result["DMS_score_bin_99th"] = (test_result["DMS_score"] >= value_99th).astype(int)
    test_result["num_mutations"] = test_result["mutant"].apply(lambda x: len(x.split("/")))
    return test_result


def calculate_metrics(args):
    grouped_indexes, group_index, cutoff_values_df = args

    row = grouped_indexes.iloc[group_index]
    replicate_paths = row["replicate_paths"]
    training_max_mut_load = int(row["train_max_mut_load"])
    dataset_name = row["dataset_name"]

    test_result = average_predictions_across_replicates(replicate_paths)
    test_result = prepare_test_result(test_result, dataset_name, cutoff_values_df)

    test_max_mut_load = 4 if training_max_mut_load == 3 else 3

    if len(test_result) > 0:
        highest_mut_load = int(test_result["num_mutations"].max())
    else:
        highest_mut_load = test_max_mut_load - 1

    rows = []
    for mut_load in range(int(test_max_mut_load), highest_mut_load + 1):
        subset = test_result[test_result["num_mutations"] == mut_load].copy()
        metrics = retrieve_metrics(subset, mut_load)
        rows.append({**metrics, "test_set_size": len(subset), "test_mut_load": mut_load})

    combined_subset = test_result[
        (test_result["num_mutations"] >= test_max_mut_load)
        & (test_result["num_mutations"] <= highest_mut_load)
    ]
    combined_metrics = retrieve_metrics(combined_subset, test_max_mut_load)
    rows.append({**combined_metrics, "test_set_size": len(combined_subset), "test_mut_load": 0})

    df = pd.DataFrame(rows)

    initial_values = row.drop(labels=["replicate_paths"]).to_dict()
    initial_values["replicate_paths"] = [list(replicate_paths)] * len(df)
    df = df.assign(**initial_values)
    return df


def filter_to_dataset_index(indexes, dataset_index):
    if dataset_index is None:
        return indexes
    summary = pd.read_csv(MAIN_DIR / "dataset_summary.csv")
    target_row = summary.iloc[dataset_index]
    target_dataset_name, _, _ = receive_dataset_vars(target_row)
    filtered = indexes[indexes["dataset_name"] == target_dataset_name].copy()
    print(f"Filtered to dataset_index={dataset_index} ({target_dataset_name}): {len(filtered)} cache rows")
    return filtered


def main():
    args = parse_args()

    indexes = load_indexes()
    indexes = filter_to_dataset_index(indexes, args.dataset_index)
    if indexes.empty:
        raise ValueError("No cache rows match the requested filter.")

    raw_dataset_names = sorted(indexes["dataset_name"].unique())
    cutoff_values_df = build_cutoff_values(raw_dataset_names)

    grouped = build_grouped_indexes(indexes)

    args_ls = [(grouped, i, cutoff_values_df) for i in range(len(grouped))]
    max_workers = min(args.workers, len(args_ls)) if args_ls else 1
    print(f"Computing metrics for {len(args_ls)} groups with {max_workers} workers")

    df_ls = []
    if max_workers <= 1:
        for arg in args_ls:
            df_ls.append(calculate_metrics(arg))
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(calculate_metrics, arg) for arg in args_ls]
            for future in futures:
                df_ls.append(future.result())

    export = pd.concat(df_ls, ignore_index=True)

    metadata = load_metadata()
    before_rows = len(export)
    export = export.merge(
        metadata,
        left_on=["dataset_name", "bin_idx", "control_replicate"],
        right_on=["dataset_name", "bin_idx", "control_replicate_join"],
        how="left",
        validate="many_to_one",
    )
    export = export.drop(columns=["control_replicate_join"])
    if len(export) != before_rows:
        raise ValueError(f"Metadata join changed row count: {before_rows} -> {len(export)}")

    if export["subset_slug"].isna().any():
        missing = export[export["subset_slug"].isna()][["dataset_name", "bin_idx", "control_replicate"]].drop_duplicates()
        raise ValueError(f"Metadata join produced NaNs for these (dataset_name, bin_idx, control_replicate) triples:\n{missing}")

    export["method"] = export["method"].map(METHOD_RENAME_DICT).fillna(export["method"])
    export["dataset_name_renamed"] = export["dataset_name"].map(DATASET_RENAME_DICT)
    export = export.dropna(subset=["dataset_name_renamed"])
    export["dataset_name"] = export["dataset_name_renamed"]
    export = export.drop(columns=["dataset_name_renamed"])

    args.export_path.parent.mkdir(parents=True, exist_ok=True)
    export.to_csv(args.export_path, index=False)
    print(f"Wrote {len(export)} rows to {args.export_path}")


if __name__ == "__main__":
    main()
