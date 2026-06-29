# Coefficient-absorption test for the p8 epistasis subsets.
#
# For each protein, compare model-implied "coefficients" of single mutations
# when ridge / FCNN are trained on the additive-like 0-20 bin vs an epistatic
# condition (20-40, 40-60, 60-80, 80-100, or random_doubles). beta_i is proxied
# by the ensemble-averaged predicted activity of single mutant i from the
# step6a/step6b cached predictions on train+val variants (cache root:
# `p8_hyperparameter_tuning_for_epistatic_residuals`). mean_epi_i is the mean
# signed epistatic residual (computed from the original DMS doubles, using the
# step1 formula -- standard or norm-by-WT depending on the dataset) of doubles
# in the epistatic subset that contain single i. The 3 additive replicates and
# 3 epistatic replicates produce 9 (r_add, r_epi) pairings per condition; we
# report mean +/- std of the summary metrics over those pairings, plus the full
# per-pairing detail.
#
# Multimutant shift-vs-additive-error metric (added):
# Spearman correlation across held-out multimutants (num_mutations >= 3) of
#   shift_v = y_hat_epi(v) - y_hat_add(v)
# against
#   err_v   = y_true(v)    - y_hat_add(v).
# A positive rho means the epistatic-trained model moves multimutant predictions
# in the direction of truth relative to the additive baseline. Multimutant
# predictions are pulled from the step5 test cache (`p8_hyperparameter_tuning`),
# which contains DMS_score alongside `activity`. Null versions: shift between
# two additive (resp. epistatic) replicates against err using the source
# replicate as baseline.
#
# Outputs (written alongside the step6 prediction caches):
#   data/benchmark/training_cache/multievolve/p8_hyperparameter_tuning_for_epistatic_residuals/per_protein.csv
#   data/benchmark/training_cache/multievolve/p8_hyperparameter_tuning_for_epistatic_residuals/per_pairing.csv

from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import scipy.stats as stats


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
# step5 cache root: same key structure as the residuals cache, but contains
# held-out test predictions (with DMS_score) instead of train+val. Used for
# the multimutant shift-vs-additive-error correlation metric.
TEST_CACHE_DIR_NAME = "p8_hyperparameter_tuning"
MIN_MUT_LOAD_FOR_MULTI = 3

# Datasets whose step1 epistatic residual is computed with WT normalization
# (mirrors step1_generate_epistatic_filtered_subsets.ipynb).
NORM_BY_WT_DATASETS = {
    "D7PM05_CLYGR_Somermeyer_2022",
    "GFP_AEQVI_Sarkisyan_2016",
    "Q6WV13_9MAXI_Somermeyer_2022",
    "Q8WTC7_9CNID_Somermeyer_2022",
}

ADDITIVE_BIN_IDX = 4  # percentile_bin == "0-20"
N_REPLICATES = 3

# Conditions to compare against the 0-20 additive baseline. Each entry is
# (label, control_type, bin_idx_fn). bin_idx_fn(replicate) returns the bin_idx
# stored in the step1 summary for that replicate (random_doubles uses 1/2/3,
# epistatic bins use a fixed bin_idx per condition).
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


# Each script entry maps a model-prefix string used by the step6 scripts to the
# cache model field stored in the prediction key. step6a/step6c (ridge) write the
# bare cache_name (e.g. "RidgeCV"); step6b/step6d (FCNN) write f"{cache_name}_{encoding}".
def build_model_specs():
    specs = []
    # ridge, fcn, ridge_indicator
    for prefix, cache_name in P8_MODEL_PREFIX_TO_CACHE_NAME.items():
        if prefix not in ("ridge", "ridge_indicator"):
            continue
        encoding = P8_MODEL_PREFIX_TO_ENCODING[prefix] # onehot, indicator - for ridge models
        specs.append({
            "prefix": prefix,
            "cache_model": cache_name,
            "encoding": encoding,
        })
    for prefix, cache_name in P8_TUNED_FCN_PREFIX_TO_CACHE_NAME.items():
        encoding = P8_TUNED_FCN_PREFIX_TO_ENCODING[prefix]
        specs.append({
            "prefix": prefix,
            "cache_model": f"{cache_name}_{encoding}",
            "encoding": encoding,
        })
    # fcn_indicator, FCNN
    for prefix, cache_name in P8_TUNED_FCN_INDICATOR_PREFIX_TO_CACHE_NAME.items():
        encoding = P8_TUNED_FCN_INDICATOR_PREFIX_TO_ENCODING[prefix] # indicator
        specs.append({
            "prefix": prefix, # fcn_indicator
            "cache_model": f"{cache_name}_{encoding}", # FCNN_indicator
            "encoding": encoding, # indicator
        })
    return specs


def parse_args():
    parser = argparse.ArgumentParser(
        description="Coefficient-absorption test (Delta beta vs mean epistatic residual per single).",
    )
    parser.add_argument(
        "dataset_index",
        nargs="?",
        type=int,
        help="Dataset index in data/benchmark/dataset_summary.csv. If omitted, run all datasets present in the step 1 subset summary.",
    )
    return parser.parse_args()


def read_cache_pkl(cache_dir: Path, keys: dict):
    """Read a step6 prediction-cache entry by key without touching the index."""
    blob = json.dumps(keys, sort_keys=True, default=str)
    key_id = hashlib.md5(blob.encode()).hexdigest()
    path = cache_dir / f"{key_id}.pkl"
    if not path.exists():
        return None
    return pd.read_pickle(path)


def load_protein_residuals(protein_csv_path: Path, wt_activity, scale_of_activity_values, norm_by_wt):
    """Replicates step1's residual computation against the original DMS CSV."""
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

    doubles_df_lookup = doubles_df.set_index("mutant")["DMS_score_log"].to_dict()
    fn = residual_norm_by_wt if norm_by_wt else residual_standard
    doubles_df["epistasis_residual"] = doubles_df["mutant"].apply(fn)
    doubles_df = doubles_df.dropna(subset=["epistasis_residual"]).copy()
    return doubles_df[["mutant", "epistasis_residual"]].reset_index(drop=True)


def ensemble_single_predictions(cache_dir, dataset_name, cache_model, encoding,
                                control_type, percentile_bin, bin_idx,
                                subset_replicate):
    """Average the 5 fold-prediction caches and return {single_mut: pred}.

    Returns None if any fold cache is missing for this subset (treat the entire
    subset as unavailable rather than silently averaging fewer folds).
    """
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
        singles = df[~df["mutant"].astype(str).str.contains("/")][["mutant", "activity"]]
        singles = singles.rename(columns={"activity": f"fold_{fold_idx}"})
        per_fold.append(singles.set_index("mutant"))
    merged = pd.concat(per_fold, axis=1, join="outer")
    return merged.mean(axis=1).to_dict()


def ensemble_multi_predictions(cache_dir, dataset_name, cache_model, encoding,
                               control_type, percentile_bin, bin_idx,
                               subset_replicate, min_mut_load=MIN_MUT_LOAD_FOR_MULTI):
    """Average the 5 fold-prediction caches for held-out multimutants.

    Returns a DataFrame indexed by mutant with columns ['pred', 'DMS_score'],
    or None if any fold cache is missing. Reads from the step5 (test) cache.
    """
    per_fold_preds = []
    dms_series = None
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
        df = df.copy()
        df["mutant"] = df["mutant"].astype(str).str.replace(":", "/", regex=False)
        n_muts = df["mutant"].apply(lambda m: len(m.split("/")))
        df = df[n_muts >= min_mut_load][["mutant", "DMS_score", "activity"]]
        if dms_series is None:
            dms_series = (
                df[["mutant", "DMS_score"]].drop_duplicates(subset="mutant").set_index("mutant")["DMS_score"]
            )
        preds = df[["mutant", "activity"]].rename(columns={"activity": f"fold_{fold_idx}"}).set_index("mutant")
        per_fold_preds.append(preds)
    if not per_fold_preds or dms_series is None or dms_series.empty:
        return None
    merged = pd.concat(per_fold_preds, axis=1, join="outer")
    out = pd.DataFrame({"pred": merged.mean(axis=1), "DMS_score": dms_series})
    out = out.dropna(subset=["pred", "DMS_score"])
    return out


def shift_err_corr(pred_source, pred_target, dms_score):
    """Spearman correlation of shift (target - source) vs additive-style error
    (y_true - source) across aligned multimutants."""
    shift = (pred_target - pred_source).to_numpy(dtype=float)
    err = (dms_score - pred_source).to_numpy(dtype=float)
    n = len(shift)
    if n < 3:
        return {"n_multimutants": n, "spearman_rho": np.nan, "spearman_pvalue": np.nan}
    rho, p = stats.spearmanr(shift, err)
    return {
        "n_multimutants": int(n),
        "spearman_rho": float(rho) if rho is not None and not np.isnan(rho) else np.nan,
        "spearman_pvalue": float(p) if p is not None and not np.isnan(p) else np.nan,
    }


def align_multi_frames(source_df, target_df):
    """Return (pred_source, pred_target, dms_score) Series aligned on mutant.
    Uses DMS_score from source_df (target_df's DMS_score is identical)."""
    if source_df is None or target_df is None or source_df.empty or target_df.empty:
        return None
    shared = source_df.index.intersection(target_df.index)
    if len(shared) == 0:
        return None
    return (
        source_df.loc[shared, "pred"],
        target_df.loc[shared, "pred"],
        source_df.loc[shared, "DMS_score"],
    )


def decompose_doubles(mutant_series):
    pairs = []
    for m in mutant_series.astype(str):
        if "/" not in m:
            continue
        a, b = m.split("/")
        pairs.append((m, a))
        pairs.append((m, b))
    return pd.DataFrame(pairs, columns=["mutant", "single"])


def compute_mean_epi_per_single(subset_doubles_df, protein_residuals_df):
    """For each single appearing in subset_doubles_df, return mean signed
    residual over the matching doubles (residuals pulled from the protein-level
    table -- never from model predictions)."""
    merged = subset_doubles_df.merge(
        protein_residuals_df[["mutant", "epistasis_residual"]],
        on="mutant",
        how="left",
    ).dropna(subset=["epistasis_residual"])
    if merged.empty:
        return pd.Series(dtype=float)
    decomposed = decompose_doubles(merged["mutant"])
    joined = decomposed.merge(
        merged[["mutant", "epistasis_residual"]], on="mutant", how="left"
    )
    return joined.groupby("single")["epistasis_residual"].mean()


def summary_stats(delta_beta, mean_epi):
    """delta_beta and mean_epi are 1-D arrays aligned by single mutation."""
    n = len(delta_beta)
    if n < 3:
        return {
            "n_singles": n,
            "spearman_rho": np.nan,
            "spearman_pvalue": np.nan,
            "concordance_frac": np.nan,
            "concordance_binom_pvalue": np.nan,
            "mean_abs_delta_beta": np.nan,
        }
    rho, p_rho = stats.spearmanr(delta_beta, mean_epi)
    sign_match = (np.sign(delta_beta) == np.sign(mean_epi)) & (mean_epi != 0) & (delta_beta != 0)
    n_eligible = int(((mean_epi != 0) & (delta_beta != 0)).sum())
    n_concordant = int(sign_match.sum())
    if n_eligible > 0:
        concordance_frac = n_concordant / n_eligible
        binom = stats.binomtest(n_concordant, n_eligible, p=0.5)
        binom_p = binom.pvalue
    else:
        concordance_frac = np.nan
        binom_p = np.nan
    mean_abs_delta_beta = float(np.mean(np.abs(delta_beta)))
    return {
        "n_singles": n,
        "spearman_rho": float(rho) if rho is not None else np.nan,
        "spearman_pvalue": float(p_rho) if p_rho is not None else np.nan,
        "concordance_frac": concordance_frac,
        "concordance_binom_pvalue": binom_p,
        "mean_abs_delta_beta": mean_abs_delta_beta,
    }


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


def run_dataset(dataset_index, target_row, dataset_subset_df, dataset_csv_path,
                cache_root_by_encoding, test_cache_root_by_encoding, model_specs):
    dataset_name, _, _ = receive_dataset_vars(target_row)
    wt_activity = target_row.get("WT_activity", np.nan)
    scale = target_row.get("scale_of_activity_values", "")
    norm_by_wt = dataset_name in NORM_BY_WT_DATASETS

    if not dataset_csv_path.exists():
        print(f"  Missing original DMS CSV for {dataset_name}: {dataset_csv_path}; skipping")
        return [], []

    print(f"Running dataset {dataset_index}: {dataset_name} (norm_by_wt={norm_by_wt})")
    protein_residuals_df = load_protein_residuals(
        dataset_csv_path, wt_activity, scale, norm_by_wt,
    )

    per_protein_rows = []
    per_pairing_rows = []

    for spec in model_specs:
        prefix = spec["prefix"]
        encoding = spec["encoding"]
        cache_model = spec["cache_model"]
        cache_dir = cache_root_by_encoding[encoding]
        test_cache_dir = test_cache_root_by_encoding[encoding]

        # Preload additive (0-20) per-replicate single-prediction tables and
        # held-out multimutant prediction tables (for the shift-vs-err metric).
        additive_preds = {}
        additive_multi_preds = {}
        for r_add in range(1, N_REPLICATES + 1):
            row = find_summary_row(
                dataset_subset_df, "epistasis_bin", ADDITIVE_PERCENTILE_BIN,
                ADDITIVE_BIN_IDX, r_add,
            )
            if row is None:
                continue
            subset_rep = coalesce_subset_replicate(
                row.get("control_replicate"), row.get("matching_replicate"),
            )
            preds = ensemble_single_predictions(
                cache_dir=cache_dir,
                dataset_name=dataset_name,
                cache_model=cache_model,
                encoding=encoding,
                control_type="epistasis_bin",
                percentile_bin=ADDITIVE_PERCENTILE_BIN,
                bin_idx=ADDITIVE_BIN_IDX,
                subset_replicate=subset_rep,
            )
            if preds is not None:
                additive_preds[r_add] = preds
            multi = ensemble_multi_predictions(
                cache_dir=test_cache_dir,
                dataset_name=dataset_name,
                cache_model=cache_model,
                encoding=encoding,
                control_type="epistasis_bin",
                percentile_bin=ADDITIVE_PERCENTILE_BIN,
                bin_idx=ADDITIVE_BIN_IDX,
                subset_replicate=subset_rep,
            )
            if multi is not None and not multi.empty:
                additive_multi_preds[r_add] = multi

        if not additive_preds:
            print(f"  [{prefix}] no additive (0-20) predictions cached; skipping model")
            continue

        for cond_label, control_type, bin_idx_fn in EPISTATIC_CONDITIONS:
            percentile_bin = CONDITION_TO_PERCENTILE_BIN[cond_label]
            # Pre-load epi predictions + mean_epi for every replicate of this condition
            # so we can compute both the test pairings and the null within-condition
            # pairings without re-fetching caches.
            epi_preds_by_rep = {}
            epi_multi_preds_by_rep = {}
            mean_epi_by_rep = {}
            for r_epi in range(1, N_REPLICATES + 1):
                bin_idx = bin_idx_fn(r_epi)
                row = find_summary_row(
                    dataset_subset_df, control_type, percentile_bin, bin_idx, r_epi,
                )
                if row is None:
                    continue
                csv_path = Path(row["csv_path"])
                if not csv_path.exists():
                    print(f"  [{prefix}] missing subset CSV {csv_path}; skipping")
                    continue
                subset_rep = coalesce_subset_replicate(
                    row.get("control_replicate"), row.get("matching_replicate"),
                )

                subset_df = pd.read_csv(csv_path)
                subset_df["mutant"] = subset_df["mutant"].astype(str).str.replace(":", "/", regex=False)
                mut_counts = subset_df["mutant"].apply(lambda x: len(x.split("/")))
                subset_doubles_df = subset_df[mut_counts == 2][["mutant"]].copy()
                if subset_doubles_df.empty:
                    continue

                mean_epi_series = compute_mean_epi_per_single(
                    subset_doubles_df, protein_residuals_df,
                )
                if mean_epi_series.empty:
                    continue

                epi_preds = ensemble_single_predictions(
                    cache_dir=cache_dir,
                    dataset_name=dataset_name,
                    cache_model=cache_model,
                    encoding=encoding,
                    control_type=control_type,
                    percentile_bin=percentile_bin,
                    bin_idx=bin_idx,
                    subset_replicate=subset_rep,
                )
                if epi_preds is None:
                    print(f"  [{prefix}] missing epi predictions for {cond_label} rep {r_epi}")
                    continue

                epi_preds_by_rep[r_epi] = epi_preds
                mean_epi_by_rep[r_epi] = mean_epi_series

                epi_multi = ensemble_multi_predictions(
                    cache_dir=test_cache_dir,
                    dataset_name=dataset_name,
                    cache_model=cache_model,
                    encoding=encoding,
                    control_type=control_type,
                    percentile_bin=percentile_bin,
                    bin_idx=bin_idx,
                    subset_replicate=subset_rep,
                )
                if epi_multi is not None and not epi_multi.empty:
                    epi_multi_preds_by_rep[r_epi] = epi_multi

            if not epi_preds_by_rep:
                continue

            test_rows = []
            null_additive_rows = []
            null_epistatic_rows = []
            multi_test_rows = []
            multi_null_additive_rows = []
            multi_null_epistatic_rows = []

            # Test pairings: 0-20 additive vs epistatic condition.
            for r_epi, epi_preds in epi_preds_by_rep.items():
                mean_epi_series = mean_epi_by_rep[r_epi]
                singles_in_subset = set(mean_epi_series.index) & set(epi_preds.keys())
                if not singles_in_subset:
                    continue
                for r_add, add_preds in additive_preds.items():
                    singles_aligned = sorted(singles_in_subset & set(add_preds.keys()))
                    if len(singles_aligned) < 3:
                        continue
                    delta = np.array(
                        [epi_preds[s] - add_preds[s] for s in singles_aligned],
                        dtype=float,
                    )
                    mean_epi = mean_epi_series.loc[singles_aligned].to_numpy(dtype=float)
                    stats_row = summary_stats(delta, mean_epi)
                    n_dropped = len(singles_in_subset) - len(singles_aligned)
                    pairing_row = {
                        "dataset_index": int(dataset_index),
                        "dataset_name": dataset_name,
                        "model": prefix,
                        "condition": cond_label,
                        "comparison_type": "test",
                        "r_add": int(r_add),
                        "r_epi": int(r_epi),
                        "n_singles_dropped_from_additive": int(n_dropped),
                        **stats_row,
                    }
                    # Cleaner multimutant metric: corr(shift, additive-side err)
                    # where shift = ŷ_epi - ŷ_add and err = y - ŷ_add.
                    add_multi = additive_multi_preds.get(r_add)
                    epi_multi = epi_multi_preds_by_rep.get(r_epi)
                    aligned = align_multi_frames(add_multi, epi_multi)
                    if aligned is not None:
                        multi_stats = shift_err_corr(*aligned)
                        pairing_row.update({f"multi_shift_err_{k}": v for k, v in multi_stats.items()})
                        multi_test_rows.append(multi_stats)
                    per_pairing_rows.append(pairing_row)
                    test_rows.append(stats_row)

            # Null additive: difference between two additive replicates, correlated
            # against the same mean_epi axis. If the test signal isn't specific to
            # epistatic-vs-additive training, this null will track too.
            additive_pair_indices = [
                (a, b) for a in additive_preds.keys() for b in additive_preds.keys() if a != b
            ]
            for r_epi, mean_epi_series in mean_epi_by_rep.items():
                singles_in_subset = set(mean_epi_series.index)
                for r_a1, r_a2 in additive_pair_indices:
                    add1 = additive_preds[r_a1]
                    add2 = additive_preds[r_a2]
                    singles_aligned = sorted(singles_in_subset & set(add1.keys()) & set(add2.keys()))
                    if len(singles_aligned) < 3:
                        continue
                    delta_null = np.array(
                        [add2[s] - add1[s] for s in singles_aligned], dtype=float,
                    )
                    mean_epi = mean_epi_series.loc[singles_aligned].to_numpy(dtype=float)
                    stats_row = summary_stats(delta_null, mean_epi)
                    pairing_row = {
                        "dataset_index": int(dataset_index),
                        "dataset_name": dataset_name,
                        "model": prefix,
                        "condition": cond_label,
                        "comparison_type": "null_additive",
                        "r_add": int(r_a1),
                        "r_epi": int(r_epi),
                        "r_add_other": int(r_a2),
                        **stats_row,
                    }
                    # Null shift: between two additive replicates; err axis uses r_a1 as baseline.
                    add1_multi = additive_multi_preds.get(r_a1)
                    add2_multi = additive_multi_preds.get(r_a2)
                    aligned = align_multi_frames(add1_multi, add2_multi)
                    if aligned is not None:
                        multi_stats = shift_err_corr(*aligned)
                        pairing_row.update({f"multi_shift_err_{k}": v for k, v in multi_stats.items()})
                        multi_null_additive_rows.append(multi_stats)
                    per_pairing_rows.append(pairing_row)
                    null_additive_rows.append(stats_row)

            # Null epistatic: difference between two epistatic replicates of the
            # same condition. Use mean_epi from r_e2 (the model whose predictions
            # are being subtracted into) so the alignment is symmetric with the
            # test direction.
            epi_pair_indices = [
                (a, b) for a in epi_preds_by_rep.keys() for b in epi_preds_by_rep.keys() if a != b
            ]
            for r_e1, r_e2 in epi_pair_indices:
                mean_epi_series = mean_epi_by_rep[r_e2]
                epi1 = epi_preds_by_rep[r_e1]
                epi2 = epi_preds_by_rep[r_e2]
                singles_aligned = sorted(set(mean_epi_series.index) & set(epi1.keys()) & set(epi2.keys()))
                if len(singles_aligned) < 3:
                    continue
                delta_null = np.array(
                    [epi2[s] - epi1[s] for s in singles_aligned], dtype=float,
                )
                mean_epi = mean_epi_series.loc[singles_aligned].to_numpy(dtype=float)
                stats_row = summary_stats(delta_null, mean_epi)
                pairing_row = {
                    "dataset_index": int(dataset_index),
                    "dataset_name": dataset_name,
                    "model": prefix,
                    "condition": cond_label,
                    "comparison_type": "null_epistatic",
                    "r_epi": int(r_e2),
                    "r_epi_other": int(r_e1),
                    **stats_row,
                }
                # Null shift: between two epistatic replicates of the same condition;
                # err axis uses r_e1 as baseline (symmetric with null_additive).
                epi1_multi = epi_multi_preds_by_rep.get(r_e1)
                epi2_multi = epi_multi_preds_by_rep.get(r_e2)
                aligned = align_multi_frames(epi1_multi, epi2_multi)
                if aligned is not None:
                    multi_stats = shift_err_corr(*aligned)
                    pairing_row.update({f"multi_shift_err_{k}": v for k, v in multi_stats.items()})
                    multi_null_epistatic_rows.append(multi_stats)
                per_pairing_rows.append(pairing_row)
                null_epistatic_rows.append(stats_row)

            if not test_rows:
                continue

            condition_rows = test_rows
            agg = pd.DataFrame(condition_rows)
            agg_null_additive = pd.DataFrame(null_additive_rows) if null_additive_rows else None
            agg_null_epistatic = pd.DataFrame(null_epistatic_rows) if null_epistatic_rows else None
            summary = {
                "dataset_index": int(dataset_index),
                "dataset_name": dataset_name,
                "model": prefix,
                "condition": cond_label,
                "n_pairings": int(len(condition_rows)),
                "n_pairings_null_additive": int(len(null_additive_rows)),
                "n_pairings_null_epistatic": int(len(null_epistatic_rows)),
            }
            for metric in [
                "spearman_rho", "spearman_pvalue",
                "concordance_frac", "concordance_binom_pvalue",
                "mean_abs_delta_beta", "n_singles",
            ]:
                summary[f"{metric}_mean"] = float(agg[metric].mean(skipna=True))
                summary[f"{metric}_std"] = float(agg[metric].std(skipna=True))
            for null_label, null_df in (
                ("null_additive", agg_null_additive),
                ("null_epistatic", agg_null_epistatic),
            ):
                if null_df is None or null_df.empty:
                    for metric in [
                        "spearman_rho", "spearman_pvalue",
                        "concordance_frac", "concordance_binom_pvalue",
                        "mean_abs_delta_beta",
                    ]:
                        summary[f"{null_label}_{metric}_mean"] = np.nan
                        summary[f"{null_label}_{metric}_std"] = np.nan
                    continue
                for metric in [
                    "spearman_rho", "spearman_pvalue",
                    "concordance_frac", "concordance_binom_pvalue",
                    "mean_abs_delta_beta",
                ]:
                    summary[f"{null_label}_{metric}_mean"] = float(null_df[metric].mean(skipna=True))
                    summary[f"{null_label}_{metric}_std"] = float(null_df[metric].std(skipna=True))

            # Multimutant shift-vs-additive-error correlation (test + nulls).
            multi_agg = pd.DataFrame(multi_test_rows) if multi_test_rows else None
            multi_null_add_agg = pd.DataFrame(multi_null_additive_rows) if multi_null_additive_rows else None
            multi_null_epi_agg = pd.DataFrame(multi_null_epistatic_rows) if multi_null_epistatic_rows else None
            summary["n_pairings_multi_shift_err"] = int(len(multi_test_rows))
            summary["n_pairings_multi_shift_err_null_additive"] = int(len(multi_null_additive_rows))
            summary["n_pairings_multi_shift_err_null_epistatic"] = int(len(multi_null_epistatic_rows))
            multi_metrics = ["spearman_rho", "spearman_pvalue", "n_multimutants"]
            for label, df_ in (
                ("multi_shift_err", multi_agg),
                ("multi_shift_err_null_additive", multi_null_add_agg),
                ("multi_shift_err_null_epistatic", multi_null_epi_agg),
            ):
                for metric in multi_metrics:
                    if df_ is None or df_.empty:
                        summary[f"{label}_{metric}_mean"] = np.nan
                        summary[f"{label}_{metric}_std"] = np.nan
                    else:
                        summary[f"{label}_{metric}_mean"] = float(df_[metric].mean(skipna=True))
                        summary[f"{label}_{metric}_std"] = float(df_[metric].std(skipna=True))

            per_protein_rows.append(summary)

    return per_protein_rows, per_pairing_rows


def main():
    args = parse_args()

    main_dir = REPO_ROOT / "data" / "benchmark"
    epistasis_subset_dir = main_dir / "epistasis_subsets"
    step1_output_dir = epistasis_subset_dir / STEP1_NOTEBOOK_STEM

    summary = pd.read_csv(main_dir / "dataset_summary.csv")
    subset_summary_df = pd.read_csv(step1_output_dir / "all_datasets_dataset_summary.csv")

    residuals_cache_root = main_dir / "training_cache" / "multievolve" / RESIDUALS_CACHE_DIR_NAME
    test_cache_root = main_dir / "training_cache" / "multievolve" / TEST_CACHE_DIR_NAME
    output_dir = residuals_cache_root
    output_dir.mkdir(parents=True, exist_ok=True)
    model_specs = build_model_specs()
    encodings_in_use = sorted({spec["encoding"] for spec in model_specs})
    cache_root_by_encoding = {enc: residuals_cache_root / enc for enc in encodings_in_use}
    test_cache_root_by_encoding = {enc: test_cache_root / enc for enc in encodings_in_use}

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

    all_per_protein = []
    all_per_pairing = []
    for dataset_index in dataset_indices_to_run:
        target_row = summary.iloc[dataset_index]
        _, dataset_fname, _ = receive_dataset_vars(target_row)
        dataset_csv_path = main_dir / "datasets" / str(dataset_fname)
        dataset_subset_df = subset_summary_df[
            subset_summary_df["dataset_index"] == dataset_index
        ].copy()
        try:
            per_protein_rows, per_pairing_rows = run_dataset(
                dataset_index=dataset_index,
                target_row=target_row,
                dataset_subset_df=dataset_subset_df,
                dataset_csv_path=dataset_csv_path,
                cache_root_by_encoding=cache_root_by_encoding,
                test_cache_root_by_encoding=test_cache_root_by_encoding,
                model_specs=model_specs,
            )
            all_per_protein.extend(per_protein_rows)
            all_per_pairing.extend(per_pairing_rows)
        except Exception as exc:
            print(f"Failed dataset {dataset_index}: {exc}")
            raise

    per_protein_path = output_dir / "per_protein.csv"
    per_pairing_path = output_dir / "per_pairing.csv"
    pd.DataFrame(all_per_protein).to_csv(per_protein_path, index=False)
    pd.DataFrame(all_per_pairing).to_csv(per_pairing_path, index=False)
    print(f"Wrote {per_protein_path}")
    print(f"Wrote {per_pairing_path}")


if __name__ == "__main__":
    main()
