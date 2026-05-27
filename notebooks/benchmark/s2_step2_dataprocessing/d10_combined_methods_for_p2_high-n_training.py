from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import math

import numpy as np
import pandas as pd
import scipy.stats as ss
from sklearn.preprocessing import MinMaxScaler
from tqdm.auto import tqdm

from multievolve.utils import *


DATA_PROCESSING_ID = "d10"
MASTER_CACHE_DIR = "p2"
BOOTSTRAP_SEED = 42
BOOTSTRAP_ITERATIONS = 10000
MAX_WORKERS_TOTAL = 64
BOOTSTRAP_CHUNK_SIZE = 250
METHODS = ["multievolve"]
ENCODINGS = ["onehot"]
TARGET_MODELS = ["fcn", "RidgeCV"]
COMPARISON_MODEL = "fcn"
BASELINE_MODEL = "RidgeCV"
TARGET_TRAIN_MAX_MUT_LOAD = 2

SCRIPT_DIR = Path(__file__).resolve().parent
MAIN_DIR = (SCRIPT_DIR / "../../../data/benchmark").resolve()
SEQ_DIR = MAIN_DIR / "sequences"
DATASETS_DIR = MAIN_DIR / "datasets"

METHOD_RENAME_DICT = {
    "vespa": "VESPA",
    "EVOLVEpro": "EVOLVEpro",
    "MULTI-evolve": "MULTI-evolve",
    "deepsequence": "DeepSequence",
    "gemme": "GEMME",
    "siteindependent": "Site-independent",
    "evmutation": "EVmutation",
    "esm_if": "ESM-IF",
    "esm_msa_1b": "ESM-MSA-1B",
    "esm1v": "ESM-1v",
    "esm2_3b": "ESM2-3B",
    "esm2_15b": "ESM2-15B",
    "proteinmpnn": "ProteinMPNN",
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

PAIR_GROUPING_VALUES = [
    "method",
    "dataset_name",
    "encoding",
    "train_max_mut_load",
    "doubles_fraction",
    "training_rounds",
]

BASE_METRIC_COLUMNS = [
    "spearman_r",
    "pearson_r",
]

PAIR_RESULT_COLUMNS = (
    [f"{model}_{metric}" for model in TARGET_MODELS for metric in BASE_METRIC_COLUMNS]
    + [f"percent_diff_vs_ridge_{metric}" for metric in BASE_METRIC_COLUMNS]
    + ["shared_test_set_size"]
)


def percent_diff_vs_ridge(compare_value, baseline_value):
    if pd.isna(compare_value) or pd.isna(baseline_value):
        return None
    if baseline_value == 0:
        return None
    return 100.0 * (compare_value - baseline_value) / abs(baseline_value)


def load_indexes():
    indexes = []

    for method in METHODS:
        if method == "multievolve":
            cache_dir = f"{MASTER_CACHE_DIR}_hyperparameter_tuning"
        else:
            cache_dir = MASTER_CACHE_DIR

        training_cache_dir_main = f"training_cache/{method}/{cache_dir}"

        for encoding in ENCODINGS:
            training_cache_dir = MAIN_DIR / training_cache_dir_main / encoding
            if training_cache_dir.exists():
                cache = TrainingCache(str(training_cache_dir))
                indexes.append(cache.index)

    if not indexes:
        raise ValueError("No training cache indexes were found for the configured methods and encodings.")

    indexes = pd.concat(indexes, ignore_index=True)
    indexes["method"] = indexes["method"].map(METHOD_RENAME_DICT)
    indexes["dataset_name"] = indexes["dataset_name"].map(DATASET_RENAME_DICT)
    indexes = indexes.dropna(subset=["dataset_name"])
    indexes = indexes[indexes["model"].isin(TARGET_MODELS)].copy()
    indexes = indexes[indexes["train_max_mut_load"].eq(TARGET_TRAIN_MAX_MUT_LOAD)].copy()
    indexes.reset_index(drop=True, inplace=True)

    print(f"Loaded {len(indexes)} runs after filtering to models {TARGET_MODELS} and train_max_mut_load={TARGET_TRAIN_MAX_MUT_LOAD}.")
    return indexes


def average_predictions_across_replicates(replicate_paths):
    replicate_results = []

    for path in replicate_paths:
        test_result = pd.read_pickle(path)
        static_columns = [col for col in ["DMS_score", "DMS_score_bin"] if col in test_result.columns]
        test_result = test_result[["mutant", *static_columns, "activity"]].copy()
        test_result["activity"] = pd.to_numeric(test_result["activity"], errors="coerce")
        replicate_results.append(test_result)

    if len(replicate_results) == 0:
        return pd.DataFrame(columns=["mutant", "DMS_score", "DMS_score_bin", "activity"])

    combined = pd.concat(replicate_results, ignore_index=True)

    agg_dict = {"activity": "mean"}
    for col in ["DMS_score", "DMS_score_bin"]:
        if col in combined.columns:
            agg_dict[col] = "first"

    averaged = combined.groupby("mutant", as_index=False).agg(agg_dict)
    averaged.dropna(subset=["activity"], inplace=True)
    return averaged


def merge_model_predictions(model_to_test_result):
    renamed_frames = []

    for model, test_result in model_to_test_result.items():
        rename_dict = {"activity": f"{model}_activity"}
        if "DMS_score" in test_result.columns:
            rename_dict["DMS_score"] = f"{model}_DMS_score"
        if "DMS_score_bin" in test_result.columns:
            rename_dict["DMS_score_bin"] = f"{model}_DMS_score_bin"

        renamed = test_result.rename(columns=rename_dict).copy()
        renamed_frames.append(renamed)

    merged = renamed_frames[0]
    for frame in renamed_frames[1:]:
        merged = merged.merge(frame, on="mutant", how="inner")

    if merged.empty:
        raise ValueError("No shared mutants remained after aligning model predictions on mutant.")

    score_columns = [f"{model}_DMS_score" for model in TARGET_MODELS if f"{model}_DMS_score" in merged.columns]
    if len(score_columns) >= 2:
        reference_score_col = score_columns[0]
        for score_col in score_columns[1:]:
            score_match = np.isclose(merged[reference_score_col], merged[score_col], equal_nan=True)
            if not bool(score_match.all()):
                raise ValueError(f"Mismatched DMS_score values found between {reference_score_col} and {score_col}.")
        merged["DMS_score"] = merged[reference_score_col]

    bin_columns = [f"{model}_DMS_score_bin" for model in TARGET_MODELS if f"{model}_DMS_score_bin" in merged.columns]
    if len(bin_columns) >= 2:
        reference_bin_col = bin_columns[0]
        for bin_col in bin_columns[1:]:
            bin_match = merged[reference_bin_col].fillna(-1).eq(merged[bin_col].fillna(-1))
            if not bool(bin_match.all()):
                raise ValueError(f"Mismatched DMS_score_bin values found between {reference_bin_col} and {bin_col}.")
        merged["DMS_score_bin"] = merged[reference_bin_col]

    required_cols = ["mutant", "DMS_score", "DMS_score_bin", *[f"{model}_activity" for model in TARGET_MODELS]]
    missing_cols = [col for col in required_cols if col not in merged.columns]
    if missing_cols:
        raise ValueError(f"Merged paired dataframe is missing required columns: {missing_cols}")

    merged = merged[required_cols].copy()
    merged.dropna(subset=[f"{model}_activity" for model in TARGET_MODELS], inplace=True)
    merged.reset_index(drop=True, inplace=True)
    return merged


def bootstrap_test_result(test_result, rng, sample_size=None):
    if len(test_result) == 0:
        return test_result.copy()

    if sample_size is None:
        sample_size = len(test_result)

    sampled_indices = rng.integers(0, len(test_result), size=sample_size)
    return test_result.iloc[sampled_indices].copy().reset_index(drop=True)


def prepare_test_result_for_metrics(test_result):
    test_result = test_result.copy()

    if len(test_result) > 0:
        scaler = MinMaxScaler()
        scaled_data = scaler.fit_transform(np.array(test_result["DMS_score"]).reshape(-1, 1))
        test_result["DMS_score_scaled"] = scaled_data
    else:
        test_result["DMS_score_scaled"] = pd.Series(dtype=float)

    test_result["num_mutations"] = test_result["mutant"].apply(lambda x: len(x.split("/")))

    return test_result


def retrieve_metrics_for_activity(test_result, activity_column):
    if len(test_result) <= 1:
        return {metric_name: None for metric_name in BASE_METRIC_COLUMNS}

    y_true = test_result["DMS_score_scaled"].values
    y_pred = test_result[activity_column].values

    return {
        "spearman_r": ss.spearmanr(y_true, y_pred).correlation,
        "pearson_r": ss.pearsonr(y_true, y_pred).correlation,
    }


def build_paired_metric_rows(test_result, training_max_mut_load):
    rows = []

    if training_max_mut_load == 3:
        test_max_mut_load = 4
    else:
        test_max_mut_load = 3

    if len(test_result) > 0:
        highest_mut_load = int(test_result["num_mutations"].max())
    else:
        highest_mut_load = test_max_mut_load - 1

    def append_metric_row(mut_load_value, subset_df):
        row = {
            "test_mut_load": mut_load_value,
            "shared_test_set_size": len(subset_df),
        }

        for model in TARGET_MODELS:
            model_metrics = retrieve_metrics_for_activity(subset_df, f"{model}_activity")
            for metric_name, metric_value in model_metrics.items():
                row[f"{model}_{metric_name}"] = metric_value

        for metric_name in BASE_METRIC_COLUMNS:
            row[f"percent_diff_vs_ridge_{metric_name}"] = percent_diff_vs_ridge(
                row.get(f"{COMPARISON_MODEL}_{metric_name}"),
                row.get(f"{BASELINE_MODEL}_{metric_name}"),
            )

        rows.append(row)

    for mut_load in range(int(test_max_mut_load), highest_mut_load + 1):
        test_result_subset_load = test_result[test_result["num_mutations"] == mut_load].copy()
        number_of_test_variants = len(test_result_subset_load)
        if number_of_test_variants < 30:
            continue
        append_metric_row(mut_load, test_result_subset_load)

    test_result_all_mut_loads = test_result[
        (test_result["num_mutations"] >= test_max_mut_load)
        & (test_result["num_mutations"] <= highest_mut_load)
    ]
    append_metric_row(0, test_result_all_mut_loads)

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["test_mut_load", *PAIR_RESULT_COLUMNS])
    return df


def generate_iteration_ranges(total_iterations, chunk_size):
    return [
        (iteration_start, min(iteration_start + chunk_size, total_iterations))
        for iteration_start in range(0, total_iterations, chunk_size)
    ]


def calculate_paired_metrics_chunk(args):
    (
        paired_test_result,
        training_max_mut_load,
        bootstrap_seed,
        iteration_start,
        iteration_end,
        initial_values_dict,
    ) = args

    bootstrap_sample_size = len(paired_test_result)
    bootstrap_dfs = []

    for bootstrap_iteration in range(iteration_start, iteration_end):
        rng = np.random.default_rng(bootstrap_seed + bootstrap_iteration)
        bootstrapped_test_result = bootstrap_test_result(
            paired_test_result,
            rng,
            sample_size=bootstrap_sample_size,
        )
        prepared_test_result = prepare_test_result_for_metrics(bootstrapped_test_result)
        bootstrap_df = build_paired_metric_rows(prepared_test_result, training_max_mut_load)
        bootstrap_df["bootstrap_iteration"] = bootstrap_iteration
        bootstrap_df["bootstrap_seed"] = bootstrap_seed
        bootstrap_df["bootstrap_sample_size"] = bootstrap_sample_size

        assignment_dict = initial_values_dict.copy()
        for model in TARGET_MODELS:
            paths_key = f"{model}_replicate_paths"
            if paths_key in assignment_dict:
                assignment_dict[paths_key] = [assignment_dict[paths_key]] * len(bootstrap_df)
        bootstrap_df = bootstrap_df.assign(**assignment_dict)
        bootstrap_dfs.append(bootstrap_df)

    if not bootstrap_dfs:
        return pd.DataFrame()
    return pd.concat(bootstrap_dfs, ignore_index=True)


def calculate_paired_metrics(args):
    (
        paired_indexes_df,
        index,
        bootstrap_seed,
        bootstrap_iterations,
        bootstrap_workers_per_condition,
        bootstrap_chunk_size,
    ) = args

    paired_row = paired_indexes_df.iloc[index]
    training_max_mut_load = paired_row["train_max_mut_load"]

    model_to_averaged_result = {}
    for model in TARGET_MODELS:
        replicate_paths = paired_row[f"{model}_replicate_paths"]
        model_to_averaged_result[model] = average_predictions_across_replicates(replicate_paths)

    paired_test_result = merge_model_predictions(model_to_averaged_result)
    bootstrap_sample_size = len(paired_test_result)

    metadata_columns_to_drop = []
    initial_values_dict = paired_row.drop(labels=metadata_columns_to_drop).to_dict()
    initial_values_dict["shared_variant_count"] = len(paired_test_result)
    for model in TARGET_MODELS:
        initial_values_dict[f"{model}_variant_count"] = len(model_to_averaged_result[model])

    if bootstrap_workers_per_condition <= 1 or bootstrap_iterations <= bootstrap_chunk_size:
        return calculate_paired_metrics_chunk(
            (
                paired_test_result,
                training_max_mut_load,
                bootstrap_seed,
                0,
                bootstrap_iterations,
                initial_values_dict,
            )
        )

    iteration_ranges = generate_iteration_ranges(bootstrap_iterations, bootstrap_chunk_size)
    chunk_args = [
        (
            paired_test_result,
            training_max_mut_load,
            bootstrap_seed,
            iteration_start,
            iteration_end,
            initial_values_dict,
        )
        for iteration_start, iteration_end in iteration_ranges
    ]

    bootstrap_dfs = []
    inner_max_workers = min(bootstrap_workers_per_condition, len(chunk_args))
    with ProcessPoolExecutor(max_workers=inner_max_workers) as executor:
        futures = [executor.submit(calculate_paired_metrics_chunk, chunk_arg) for chunk_arg in chunk_args]
        for future in as_completed(futures):
            bootstrap_dfs.append(future.result())

    return pd.concat(bootstrap_dfs, ignore_index=True)


def build_paired_grouped_indexes(indexes):
    indexes_for_grouping = indexes.copy()

    pair_grouping_values = [col for col in PAIR_GROUPING_VALUES if col in indexes_for_grouping.columns]
    missing_grouping_values = [col for col in PAIR_GROUPING_VALUES if col not in indexes_for_grouping.columns]

    if len(pair_grouping_values) == 0:
        raise ValueError("No valid grouping columns were found in indexes for paired comparison.")

    if len(missing_grouping_values) > 0:
        print(f"Skipping missing grouping columns: {missing_grouping_values}")

    print(f"Grouping paired comparisons by: {pair_grouping_values}")

    model_grouping_values = pair_grouping_values + ["model"]

    path_groups = (
        indexes_for_grouping.groupby(model_grouping_values, dropna=False)["path"]
        .agg(list)
        .reset_index(name="replicate_paths")
    )

    replicate_counts = (
        indexes_for_grouping.groupby(model_grouping_values, dropna=False)["replicate"]
        .nunique()
        .reset_index(name="replicate_count")
    )

    variant_counts = (
        indexes_for_grouping.groupby(model_grouping_values, dropna=False)["variants"]
        .first()
        .reset_index(name="variant_count")
    )

    grouped_indexes = path_groups.merge(replicate_counts, on=model_grouping_values, how="left")
    grouped_indexes = grouped_indexes.merge(variant_counts, on=model_grouping_values, how="left")

    value_columns = ["replicate_paths", "replicate_count", "variant_count"]
    grouped_indexes = grouped_indexes.pivot_table(
        index=pair_grouping_values,
        columns="model",
        values=value_columns,
        aggfunc="first",
    ).reset_index()

    flattened_columns = []
    for col in grouped_indexes.columns.to_flat_index():
        if not isinstance(col, tuple):
            flattened_columns.append(col)
            continue

        value_name, model = col
        if model == "":
            flattened_columns.append(value_name)
        else:
            flattened_columns.append(f"{model}_{value_name}")
    grouped_indexes.columns = flattened_columns

    required_columns = [f"{model}_replicate_paths" for model in TARGET_MODELS]
    grouped_indexes = grouped_indexes.dropna(subset=required_columns).copy()
    grouped_indexes.reset_index(drop=True, inplace=True)

    print(f"Original filtered runs: {len(indexes_for_grouping)}")
    print(f"Paired grouped conditions retained: {len(grouped_indexes)}")
    return grouped_indexes


def build_summary(export_raw):
    summary_source = export_raw.copy()
    for model in TARGET_MODELS:
        paths_col = f"{model}_replicate_paths"
        if paths_col in summary_source.columns:
            summary_source[paths_col] = summary_source[paths_col].apply(
                lambda x: "|".join(map(str, x)) if isinstance(x, (list, tuple)) else x
            )

    groupby_columns = [
        col for col in summary_source.columns if col not in PAIR_RESULT_COLUMNS + ["bootstrap_iteration"]
    ]

    summary_frames = []
    for metric_column in PAIR_RESULT_COLUMNS:
        metric_summary = (
            summary_source.groupby(groupby_columns, dropna=False)[metric_column]
            .agg(
                mean="mean",
                ci_lower=lambda s: s.quantile(0.025),
                ci_upper=lambda s: s.quantile(0.975),
            )
            .reset_index()
        )
        metric_summary = metric_summary.rename(
            columns={
                "mean": f"{metric_column}_mean",
                "ci_lower": f"{metric_column}_ci_lower",
                "ci_upper": f"{metric_column}_ci_upper",
            }
        )
        summary_frames.append(metric_summary)

    export_summary = summary_frames[0]
    for metric_summary in summary_frames[1:]:
        export_summary = export_summary.merge(metric_summary, on=groupby_columns, how="left")

    return export_summary


def main():
    indexes = load_indexes()
    paired_grouped_indexes = build_paired_grouped_indexes(indexes)

    n_conditions = len(paired_grouped_indexes)
    if n_conditions == 0:
        raise ValueError("No paired grouped conditions were available after filtering.")

    condition_workers = min(MAX_WORKERS_TOTAL, n_conditions)
    if n_conditions < MAX_WORKERS_TOTAL:
        bootstrap_workers_per_condition = max(1, MAX_WORKERS_TOTAL // n_conditions)
    else:
        bootstrap_workers_per_condition = 1

    print(f"Using up to {condition_workers} condition workers.")
    print(f"Using up to {bootstrap_workers_per_condition} bootstrap workers per condition.")
    print(f"Bootstrap chunk size: {BOOTSTRAP_CHUNK_SIZE} iterations.")

    args_ls = [
        (
            paired_grouped_indexes,
            index,
            BOOTSTRAP_SEED,
            BOOTSTRAP_ITERATIONS,
            bootstrap_workers_per_condition,
            BOOTSTRAP_CHUNK_SIZE,
        )
        for index in range(len(paired_grouped_indexes))
    ]

    print(f"Submitting {len(args_ls)} paired grouped conditions for processing.")

    max_workers = condition_workers if args_ls else 1
    df_ls = []

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(calculate_paired_metrics, args): args[1] for args in args_ls}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processed paired grouped conditions"):
            df_ls.append(future.result())

    export_raw = pd.concat(df_ls, ignore_index=True)
    export_summary = build_summary(export_raw)

    raw_export_path = MAIN_DIR / "training_cache" / f"index_processed_{DATA_PROCESSING_ID}_combined_methods_{MASTER_CACHE_DIR}.parquet"
    summary_export_path = MAIN_DIR / "training_cache" / f"index_processed_{DATA_PROCESSING_ID}_combined_methods_{MASTER_CACHE_DIR}_summary.csv"

    parquet_drop_columns = [
        "fcn_replicate_paths",
        "RidgeCV_replicate_paths",
        "bootstrap_seed",
        "bootstrap_sample_size",
        "fcn_variant_count",
        "RidgeCV_variant_count",
        "shared_variant_count",
        "doubles_fraction",
        "training_rounds",
        "fcn_replicate_count",
        "RidgeCV_replicate_count",
    ]
    export_raw = export_raw.drop(
        columns=[col for col in parquet_drop_columns if col in export_raw.columns]
    )

    export_raw.to_parquet(raw_export_path, index=False)
    export_summary.to_csv(summary_export_path, index=False)

    print(f"Raw bootstrap export saved to: {raw_export_path}")
    print(f"Summary bootstrap export saved to: {summary_export_path}")
    print(f"Raw export shape: {export_raw.shape}")
    print(f"Summary export shape: {export_summary.shape}")


if __name__ == "__main__":
    main()
