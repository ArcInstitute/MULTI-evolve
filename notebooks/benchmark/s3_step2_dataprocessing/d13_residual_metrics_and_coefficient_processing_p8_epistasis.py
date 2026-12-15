# Per-double predicted vs measured epistatic-residual metrics for the p8
# epistasis subsets.
#
# For each (dataset, model, condition, subset_replicate) covered by the step6
# prediction caches (the same caches d11 reads), this script:
#
#   1. Loads the 5 per-fold prediction pickles for the subset.
#   2. For every double A/B present in the cache, computes
#         pred_residual_fold_i = pred_i(A/B) - pred_i(A) - pred_i(B)
#         pred_residual_mean   = mean over folds with all three predictions
#   3. Joins against the measured per-double residual from the original DMS CSV
#      (standard or WT-normalized, mirroring step1 via d11's load_protein_residuals).
#   4. Aggregates (true_residual, pred_residual_mean) into the same family of
#      summary metrics as
#      exclude_files/s4_v1_20260511/s4_step2_dataprocessing/compute_epistasis_metrics_synthetic_data_simulation.py
#      (Pearson, Spearman, MAE, RMSE, bias, skill_vs_additive, R^2_eps, etc.).
#
# Output (written alongside the step6 prediction caches):
#   data/benchmark/training_cache/multievolve/p8_hyperparameter_tuning_for_epistatic_residuals/per_subset.csv

from pathlib import Path
import argparse
import hashlib
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from multievolve.utils import receive_dataset_vars  # noqa: E402

from multievolve.utils.epistasis_workflow_utils import (  # noqa: E402
    P8_FOLDS_PER_SUBSET,
    P8_MODEL_PREFIX_TO_CACHE_NAME,
    P8_MODEL_PREFIX_TO_ENCODING,
    P8_TUNED_FCN_INDICATOR_PREFIX_TO_CACHE_NAME,
    P8_TUNED_FCN_INDICATOR_PREFIX_TO_ENCODING,
    P8_TUNED_FCN_PREFIX_TO_CACHE_NAME,
    P8_TUNED_FCN_PREFIX_TO_ENCODING,
    build_p8_cache_keys,
    coalesce_subset_replicate,
)


STEP1_NOTEBOOK_STEM = "step1_generate_epistatic_filtered_subsets"
RESIDUALS_CACHE_DIR_NAME = "p8_hyperparameter_tuning_for_epistatic_residuals"

NORM_BY_WT_DATASETS = {
    "D7PM05_CLYGR_Somermeyer_2022",
    "GFP_AEQVI_Sarkisyan_2016",
    "Q6WV13_9MAXI_Somermeyer_2022",
    "Q8WTC7_9CNID_Somermeyer_2022",
}

ADDITIVE_BIN_IDX = 4
N_REPLICATES = 3

EPISTATIC_CONDITIONS = [
    ("bin_20_40", "epistasis_bin", lambda r: 5),
    ("bin_40_60", "epistasis_bin", lambda r: 6),
    ("bin_60_80", "epistasis_bin", lambda r: 7),
    ("bin_80_100", "epistasis_bin", lambda r: 8),
    ("random_doubles", "random_doubles", lambda r: r),
]

CONDITION_TO_PERCENTILE_BIN = {
    "bin_20_40": "20-40",
    "bin_40_60": "40-60",
    "bin_60_80": "60-80",
    "bin_80_100": "80-100",
    "random_doubles": "random",
}

ADDITIVE_LABEL = "bin_00_20"
ADDITIVE_PERCENTILE_BIN = "0-20"

# All conditions (additive 0-20 + the 5 epistatic) walked uniformly in run_dataset.
ALL_CONDITIONS = [
    (ADDITIVE_LABEL, "epistasis_bin", ADDITIVE_PERCENTILE_BIN, lambda r: ADDITIVE_BIN_IDX),
] + [
    (label, control_type, CONDITION_TO_PERCENTILE_BIN[label], bin_idx_fn)
    for (label, control_type, bin_idx_fn) in EPISTATIC_CONDITIONS
]

STD_FLOOR = 1e-10
SS_TOT_FLOOR = 1e-20
BASELINE_MAE_FLOOR = 1e-12


def build_model_specs():
    specs = []
    for prefix, cache_name in P8_MODEL_PREFIX_TO_CACHE_NAME.items():
        if prefix not in ("ridge", "ridge_indicator"):
            continue
        encoding = P8_MODEL_PREFIX_TO_ENCODING[prefix]
        specs.append({"prefix": prefix, "cache_model": cache_name, "encoding": encoding})
    for prefix, cache_name in P8_TUNED_FCN_PREFIX_TO_CACHE_NAME.items():
        encoding = P8_TUNED_FCN_PREFIX_TO_ENCODING[prefix]
        specs.append({"prefix": prefix, "cache_model": f"{cache_name}_{encoding}", "encoding": encoding})
    for prefix, cache_name in P8_TUNED_FCN_INDICATOR_PREFIX_TO_CACHE_NAME.items():
        encoding = P8_TUNED_FCN_INDICATOR_PREFIX_TO_ENCODING[prefix]
        specs.append({"prefix": prefix, "cache_model": f"{cache_name}_{encoding}", "encoding": encoding})
    return specs


def parse_args():
    parser = argparse.ArgumentParser(
        description="Per-double predicted vs measured epistatic-residual metrics for the p8 subsets.",
    )
    parser.add_argument(
        "dataset_index",
        nargs="?",
        type=int,
        help="Dataset index in data/benchmark/dataset_summary.csv. "
             "If omitted, run all datasets present in the step 1 subset summary.",
    )
    return parser.parse_args()


def read_cache_pkl(cache_dir: Path, keys: dict):
    blob = json.dumps(keys, sort_keys=True, default=str)
    key_id = hashlib.md5(blob.encode()).hexdigest()
    path = cache_dir / f"{key_id}.pkl"
    if not path.exists():
        return None
    return pd.read_pickle(path)


def find_summary_row(dataset_subset_df, control_type, percentile_bin, bin_idx, replicate):
    sub = dataset_subset_df[
        (dataset_subset_df["control_type"] == control_type)
        & (dataset_subset_df["percentile_bin"].astype(str) == str(percentile_bin))
        & (dataset_subset_df["bin_idx"] == int(bin_idx))
    ]
    if control_type == "random_doubles":
        sub = sub[sub["control_replicate"].astype("Int64") == int(replicate)]
    else:
        sub = sub[sub["matching_replicate"].astype("Int64") == int(replicate)]
    if sub.empty:
        return None
    return sub.iloc[0]


def load_protein_residuals(protein_csv_path: Path, wt_activity, scale_of_activity_values, norm_by_wt):
    """Same residual definition as d11 / step1, returned as one row per double."""
    df = pd.read_csv(protein_csv_path)
    df["mutant"] = df["mutant"].astype(str).str.replace(":", "/", regex=False)
    df["num_mutations"] = df["mutant"].apply(lambda x: len(x.split("/")))

    if "log" not in str(scale_of_activity_values):
        df["DMS_score_log"] = np.log10(df["DMS_score"])
        wt_log = np.log10(wt_activity) if pd.notna(wt_activity) else np.nan
    else:
        df["DMS_score_log"] = df["DMS_score"]
        wt_log = wt_activity

    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["DMS_score_log"]).copy()

    singles_score = (
        df[df["num_mutations"] == 1].set_index("mutant")["DMS_score_log"].to_dict()
    )
    doubles_df = df[df["num_mutations"] == 2].copy()
    doubles_df_lookup = doubles_df.set_index("mutant")["DMS_score_log"].to_dict()

    def residual_standard(mut):
        m1, m2 = mut.split("/")
        s1 = singles_score.get(m1)
        s2 = singles_score.get(m2)
        d = doubles_df_lookup.get(mut)
        if s1 is None or s2 is None or d is None:
            return np.nan
        return d - s1 - s2

    def residual_norm_by_wt(mut):
        m1, m2 = mut.split("/")
        s1 = singles_score.get(m1)
        s2 = singles_score.get(m2)
        d = doubles_df_lookup.get(mut)
        if s1 is None or s2 is None or d is None or pd.isna(wt_log):
            return np.nan
        return (d - wt_log) - ((s1 - wt_log) + (s2 - wt_log))

    fn = residual_norm_by_wt if norm_by_wt else residual_standard
    doubles_df["epistasis_residual"] = doubles_df["mutant"].apply(fn)
    doubles_df = doubles_df.dropna(subset=["epistasis_residual"]).copy()
    return (
        doubles_df[["mutant", "epistasis_residual"]].reset_index(drop=True),
        singles_score,
    )


def load_fold_predictions(cache_dir, dataset_name, cache_model, encoding,
                          control_type, percentile_bin, bin_idx, subset_replicate):
    """Return list of 5 per-fold DataFrames (columns: mutant, activity). None if any fold missing."""
    per_fold = []
    for fold_idx in range(P8_FOLDS_PER_SUBSET):
        keys = build_p8_cache_keys(
            dataset_name=dataset_name,
            model=cache_model,
            control_type=control_type,
            percentile_bin=percentile_bin,
            bin_idx=int(bin_idx),
            control_replicate=subset_replicate,
            replicate=fold_idx + 1,
            encoding=encoding,
            train_max_mut_load=2,
        )
        df = read_cache_pkl(cache_dir, keys)
        if df is None:
            return None
        per_fold.append(df[["mutant", "activity"]].copy())
    return per_fold


def extract_ensemble_singles(fold_dfs):
    """Ensemble-average single-mutant predictions from the same fold caches
    that compute_pred_residuals consumes. Returns {single_mut: mean_pred}."""
    per_fold = []
    for i, df in enumerate(fold_dfs):
        singles = df[~df["mutant"].astype(str).str.contains("/")][["mutant", "activity"]].copy()
        singles = singles.rename(columns={"activity": f"fold_{i}"})
        per_fold.append(singles.set_index("mutant"))
    if not per_fold:
        return {}
    merged = pd.concat(per_fold, axis=1, join="outer")
    return merged.mean(axis=1, skipna=True).dropna().to_dict()


def mean_epi_per_single(subset_doubles_df, protein_residuals_df):
    """Mean signed measured epistatic residual per single mutant appearing in
    the subset's doubles. Mirrors d11.compute_mean_epi_per_single."""
    merged = subset_doubles_df.merge(
        protein_residuals_df[["mutant", "epistasis_residual"]],
        on="mutant",
        how="left",
    ).dropna(subset=["epistasis_residual"])
    if merged.empty:
        return pd.Series(dtype=float)
    pairs = []
    for m in merged["mutant"].astype(str):
        if "/" not in m:
            continue
        a, b = m.split("/")
        pairs.append((m, a))
        pairs.append((m, b))
    decomposed = pd.DataFrame(pairs, columns=["mutant", "single"])
    joined = decomposed.merge(
        merged[["mutant", "epistasis_residual"]], on="mutant", how="left"
    )
    return joined.groupby("single")["epistasis_residual"].mean()


def coeff_absorption_r2(x, y):
    """Return {pearson_r2, r2_coeff_det, n_singles} for paired 1D arrays."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = int(x.size)
    out = {"pearson_r2": float("nan"), "r2_coeff_det": float("nan"), "n_singles": n}
    if n < 2:
        return out
    r, _ = safe_correlation(x, y, "pearson")
    out["pearson_r2"] = float("nan") if np.isnan(r) else float(r * r)
    y_mean = float(y.mean())
    ss_tot = float(np.sum((y - y_mean) ** 2))
    if ss_tot >= SS_TOT_FLOOR:
        ss_res = float(np.sum((y - x) ** 2))
        out["r2_coeff_det"] = 1.0 - ss_res / ss_tot
    return out


def compute_pred_residuals(fold_dfs):
    """For every double A/B in the union of fold caches, compute pred(A/B) - pred(A) - pred(B)
    per fold and the mean across folds that had all three predictions."""
    fold_lookups = []
    for df in fold_dfs:
        # Drop NaNs and dedupe within a fold; cache rows are typically unique already.
        clean = df.dropna(subset=["activity"])
        fold_lookups.append(dict(zip(clean["mutant"].astype(str), clean["activity"].astype(float))))

    double_mutants = set()
    for lk in fold_lookups:
        for m in lk.keys():
            if "/" in m:
                double_mutants.add(m)

    n_folds = len(fold_dfs)
    records = []
    for double in double_mutants:
        parts = double.split("/")
        if len(parts) != 2:
            continue
        a, b = parts

        per_fold_resids = [np.nan] * n_folds
        for i, lk in enumerate(fold_lookups):
            pa = lk.get(a)
            pb = lk.get(b)
            pab = lk.get(double)
            if pa is None or pb is None or pab is None:
                continue
            per_fold_resids[i] = pab - pa - pb

        finite = [r for r in per_fold_resids if not (r is None or np.isnan(r))]
        if not finite:
            continue
        record = {
            "mutant": double,
            "single_a": a,
            "single_b": b,
            "pred_residual_mean": float(np.mean(finite)),
            "n_folds_used": int(len(finite)),
        }
        for i, r in enumerate(per_fold_resids):
            record[f"pred_residual_fold{i}"] = float(r) if not (r is None or np.isnan(r)) else np.nan
        records.append(record)

    return pd.DataFrame.from_records(records)


def safe_correlation(x, y, method):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 2 or y.size < 2:
        return float("nan"), float("nan")
    if x.std(ddof=0) < STD_FLOOR or y.std(ddof=0) < STD_FLOOR:
        return float("nan"), float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if method == "pearson":
            r, p = pearsonr(x, y)
        else:
            r, p = spearmanr(x, y)
    return float(r), float(p)


def summarize(merged_df):
    """Compute summary metrics from a DataFrame with true_residual + pred_residual_mean."""
    n = len(merged_df)
    nan_summary = {
        "n_doubles": n,
        "true_residual_mean": float("nan"),
        "true_residual_std": float("nan"),
        "pred_residual_mean_avg": float("nan"),
        "pred_residual_std": float("nan"),
        "mae": float("nan"),
        "sad": float("nan"),
        "rmse": float("nan"),
        "bias": float("nan"),
        "pearson_r": float("nan"),
        "pearson_p": float("nan"),
        "spearman_r": float("nan"),
        "spearman_p": float("nan"),
        "mae_additive_baseline": float("nan"),
        "skill_vs_additive": float("nan"),
        "nrmse_epsilon": float("nan"),
        "r2_epsilon": float("nan"),
        "r2_epsilon_centered": float("nan"),
    }
    if n == 0:
        return nan_summary

    true_arr = merged_df["true_residual"].to_numpy(dtype=float)
    pred_arr = merged_df["pred_residual_mean"].to_numpy(dtype=float)
    diffs = pred_arr - true_arr
    abs_diffs = np.abs(diffs)

    true_std = float(true_arr.std(ddof=0))
    true_mean = float(true_arr.mean())
    pred_std = float(pred_arr.std(ddof=0))
    pred_mean = float(pred_arr.mean())

    mae = float(abs_diffs.mean())
    sad = float(abs_diffs.sum())
    rmse = float(np.sqrt(np.mean(diffs ** 2)))
    bias = float(diffs.mean())

    pearson_r, pearson_p = safe_correlation(true_arr, pred_arr, "pearson")
    spearman_r, spearman_p = safe_correlation(true_arr, pred_arr, "spearman")

    mae_baseline = float(np.abs(true_arr).mean())
    skill = float("nan") if mae_baseline < BASELINE_MAE_FLOOR else 1.0 - mae / mae_baseline
    nrmse_eps = float("nan") if true_std < STD_FLOOR else rmse / true_std

    ss_res = float(np.sum(diffs ** 2))
    ss_tot = float(np.sum((true_arr - true_mean) ** 2))
    r2_eps = float("nan") if ss_tot < SS_TOT_FLOOR else 1.0 - ss_res / ss_tot

    centered_diffs = (pred_arr - pred_mean) - (true_arr - true_mean)
    ss_res_centered = float(np.sum(centered_diffs ** 2))
    r2_eps_centered = float("nan") if ss_tot < SS_TOT_FLOOR else 1.0 - ss_res_centered / ss_tot

    return {
        "n_doubles": n,
        "true_residual_mean": true_mean,
        "true_residual_std": true_std,
        "pred_residual_mean_avg": pred_mean,
        "pred_residual_std": pred_std,
        "mae": mae,
        "sad": sad,
        "rmse": rmse,
        "bias": bias,
        "pearson_r": pearson_r,
        "pearson_p": pearson_p,
        "spearman_r": spearman_r,
        "spearman_p": spearman_p,
        "mae_additive_baseline": mae_baseline,
        "skill_vs_additive": skill,
        "nrmse_epsilon": nrmse_eps,
        "r2_epsilon": r2_eps,
        "r2_epsilon_centered": r2_eps_centered,
    }


def run_dataset(dataset_index, target_row, dataset_subset_df, dataset_csv_path,
                cache_root_by_encoding, model_specs):
    dataset_name, _, _ = receive_dataset_vars(target_row)
    wt_activity = target_row.get("WT_activity", np.nan)
    scale = target_row.get("scale_of_activity_values", "")
    norm_by_wt = dataset_name in NORM_BY_WT_DATASETS

    if not dataset_csv_path.exists():
        print(f"  Missing original DMS CSV for {dataset_name}: {dataset_csv_path}; skipping")
        return [], []

    print(f"Running dataset {dataset_index}: {dataset_name} (norm_by_wt={norm_by_wt})")
    protein_residuals_df, singles_score = load_protein_residuals(
        dataset_csv_path, wt_activity, scale, norm_by_wt,
    )

    per_subset_rows = []

    for spec in model_specs:
        prefix = spec["prefix"]
        encoding = spec["encoding"]
        cache_model = spec["cache_model"]
        cache_dir = cache_root_by_encoding[encoding]

        for cond_label, control_type, percentile_bin, bin_idx_fn in ALL_CONDITIONS:
            for replicate in range(1, N_REPLICATES + 1):
                bin_idx = bin_idx_fn(replicate)
                row = find_summary_row(
                    dataset_subset_df, control_type, percentile_bin, bin_idx, replicate,
                )
                if row is None:
                    continue
                subset_rep = coalesce_subset_replicate(
                    row.get("control_replicate"), row.get("matching_replicate"),
                )

                fold_dfs = load_fold_predictions(
                    cache_dir=cache_dir,
                    dataset_name=dataset_name,
                    cache_model=cache_model,
                    encoding=encoding,
                    control_type=control_type,
                    percentile_bin=percentile_bin,
                    bin_idx=bin_idx,
                    subset_replicate=subset_rep,
                )
                if fold_dfs is None:
                    continue

                pred_resids_df = compute_pred_residuals(fold_dfs)
                if pred_resids_df.empty:
                    continue

                merged = pred_resids_df.merge(
                    protein_residuals_df.rename(columns={"epistasis_residual": "true_residual"}),
                    on="mutant",
                    how="inner",
                )

                n_pred = len(pred_resids_df)
                n_merged = len(merged)
                metrics = summarize(merged)

                pair_a = {"pearson_r2": float("nan"), "r2_coeff_det": float("nan"), "n_singles": 0}
                pair_b = {"pearson_r2": float("nan"), "r2_coeff_det": float("nan"), "n_singles": 0}
                subset_csv_path = Path(row["csv_path"]) if pd.notna(row.get("csv_path", np.nan)) else None
                if subset_csv_path is not None and subset_csv_path.exists():
                    subset_df = pd.read_csv(subset_csv_path)
                    subset_df["mutant"] = subset_df["mutant"].astype(str).str.replace(":", "/", regex=False)
                    mut_counts = subset_df["mutant"].apply(lambda x: len(x.split("/")))
                    subset_doubles_df = subset_df[mut_counts == 2][["mutant"]].copy()

                    mean_epi_series = mean_epi_per_single(subset_doubles_df, protein_residuals_df)
                    pred_singles = extract_ensemble_singles(fold_dfs)

                    if not mean_epi_series.empty and pred_singles:
                        singles_a = sorted(set(mean_epi_series.index) & set(pred_singles.keys()))
                        if singles_a:
                            x_a = np.array([pred_singles[s] for s in singles_a], dtype=float)
                            y_a = mean_epi_series.loc[singles_a].to_numpy(dtype=float)
                            pair_a = coeff_absorption_r2(x_a, y_a)

                            singles_b = [s for s in singles_a if s in singles_score]
                            if singles_b:
                                x_b = np.array(
                                    [pred_singles[s] - singles_score[s] for s in singles_b],
                                    dtype=float,
                                )
                                y_b = mean_epi_series.loc[singles_b].to_numpy(dtype=float)
                                pair_b = coeff_absorption_r2(x_b, y_b)

                base_meta = {
                    "dataset_index": int(dataset_index),
                    "dataset_name": dataset_name,
                    "model": prefix,
                    "encoding": encoding,
                    "condition": cond_label,
                    "control_type": control_type,
                    "percentile_bin": percentile_bin,
                    "bin_idx": int(bin_idx),
                    "replicate": int(replicate),
                    "subset_replicate": int(subset_rep) if subset_rep is not None else np.nan,
                }
                summary_row = {
                    **base_meta,
                    "n_doubles_with_pred": int(n_pred),
                    "n_doubles_dropped_no_measured": int(n_pred - n_merged),
                    **metrics,
                    "pairA_n_singles": int(pair_a["n_singles"]),
                    "pairA_pearson_r2": pair_a["pearson_r2"],
                    "pairA_r2_coeff_det": pair_a["r2_coeff_det"],
                    "pairB_n_singles": int(pair_b["n_singles"]),
                    "pairB_pearson_r2": pair_b["pearson_r2"],
                    "pairB_r2_coeff_det": pair_b["r2_coeff_det"],
                }
                per_subset_rows.append(summary_row)

    return per_subset_rows


def main():
    args = parse_args()

    main_dir = REPO_ROOT / "data" / "benchmark"
    epistasis_subset_dir = main_dir / "epistasis_subsets"
    step1_output_dir = epistasis_subset_dir / STEP1_NOTEBOOK_STEM

    summary = pd.read_csv(main_dir / "dataset_summary.csv")
    subset_summary_df = pd.read_csv(step1_output_dir / "all_datasets_dataset_summary.csv")

    residuals_cache_root = main_dir / "training_cache" / "multievolve" / RESIDUALS_CACHE_DIR_NAME
    output_dir = residuals_cache_root
    output_dir.mkdir(parents=True, exist_ok=True)

    model_specs = build_model_specs()
    encodings_in_use = sorted({spec["encoding"] for spec in model_specs})
    cache_root_by_encoding = {enc: residuals_cache_root / enc for enc in encodings_in_use}

    dataset_indices_available = sorted(
        subset_summary_df["dataset_index"].dropna().astype(int).unique().tolist()
    )
    if args.dataset_index is not None:
        if args.dataset_index not in dataset_indices_available:
            raise IndexError(
                f"dataset_index {args.dataset_index} not present in step 1 subset summary. "
                f"Available: {dataset_indices_available}"
            )
        dataset_indices_to_run = [args.dataset_index]
    else:
        dataset_indices_to_run = dataset_indices_available

    all_per_subset = []
    for dataset_index in dataset_indices_to_run:
        target_row = summary.iloc[dataset_index]
        _, dataset_fname, _ = receive_dataset_vars(target_row)
        dataset_csv_path = main_dir / "datasets" / str(dataset_fname)
        dataset_subset_df = subset_summary_df[
            subset_summary_df["dataset_index"] == dataset_index
        ].copy()
        try:
            per_subset_rows = run_dataset(
                dataset_index=dataset_index,
                target_row=target_row,
                dataset_subset_df=dataset_subset_df,
                dataset_csv_path=dataset_csv_path,
                cache_root_by_encoding=cache_root_by_encoding,
                model_specs=model_specs,
            )
            all_per_subset.extend(per_subset_rows)
        except Exception as exc:
            print(f"Failed dataset {dataset_index}: {exc}")
            raise

    per_subset_path = output_dir / "per_subset.csv"
    pd.DataFrame(all_per_subset).to_csv(per_subset_path, index=False)
    print(f"Wrote {per_subset_path} ({len(all_per_subset)} rows)")


if __name__ == "__main__":
    main()
