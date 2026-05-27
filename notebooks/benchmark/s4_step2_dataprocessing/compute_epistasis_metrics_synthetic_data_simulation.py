"""Compute per-double epistatic residuals and summary metrics from the
synthetic-data training caches.

For each cache entry produced by ``step2_train_synthetic_datasets.py`` (one per
``(dataset_file, encoding, model)`` combo), this script:

  1. Loads the cached prediction DataFrame from disk.
  2. For every double mutant ``A/B``, computes
        true_residual    = property_value(A/B) - property_value(A) - property_value(B)
        pred_residual_i  = pred_fold_i(A/B) - pred_fold_i(A) - pred_fold_i(B)
        pred_residual    = mean over folds of pred_residual_i
  3. Aggregates the (true, pred) residual vectors into a per-cache-entry
     summary row of correlation, error, and skill metrics.
  4. Adds Pearson/Spearman correlations on the held-out test mutants
     (``mut_load >= min_test_muts``), comparing the clean ``property_value``
     against ``predicted_activity_mean``.

Outputs:
  data/benchmark/training_cache/synthetic_data_simulation.csv
  data/benchmark/training_cache/synthetic_data_simulation_residuals.parquet
"""
from pathlib import Path
import argparse
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))


SYNTHETIC_DATA_DIRNAME = "synthetic_data"
ENCODINGS = ("onehot", "indicator")
STD_FLOOR = 1e-10  # below this we treat the residual std as zero
SS_TOT_FLOOR = 1e-20  # below this we treat sum-of-squares-total as zero
BASELINE_MAE_FLOOR = 1e-12

# Metadata columns from the TrainingCache index that we want to carry into the
# summary output. Anything else in the index is preserved on a best-effort basis.
PRIMARY_METADATA_COLUMNS = [
    "key_id",
    "path",
    "variants",
    "method",
    "dataset_group",
    "dataset_file",
    "sweep",
    "encoding",
    "model",
    "noise_stdev",
    "epi_mean",
    "epi_stdev",
    "replicate",
    "seed",
    "max_train_muts",
    "min_test_muts",
    "k_folds",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--encoding",
        choices=("onehot", "indicator", "all"),
        default="all",
        help="Which encoding's cache to scan (default: all).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N index rows per encoding (for smoke-testing).",
    )
    parser.add_argument(
        "--summary-out",
        type=str,
        default=None,
        help="Override the path to the summary CSV.",
    )
    parser.add_argument(
        "--residuals-out",
        type=str,
        default=None,
        help="Override the path to the per-double residuals parquet.",
    )
    parser.add_argument(
        "--save-residuals",
        action="store_true",
        help="Also write the per-double residuals parquet. "
             "Off by default — only the summary CSV is written.",
    )
    parser.add_argument(
        "--cache-root",
        type=str,
        default=None,
        help="Override the cache root (defaults to "
             "data/benchmark/training_cache/multievolve/synthetic_data).",
    )
    return parser.parse_args()


def detect_fold_columns(df):
    """Return the sorted list of `predicted_activity_fold{i}` column names."""
    fold_cols = [c for c in df.columns if c.startswith("predicted_activity_fold")]

    def fold_idx(c):
        try:
            return int(c[len("predicted_activity_fold"):])
        except ValueError:
            return -1

    fold_cols = [c for c in fold_cols if fold_idx(c) >= 0]
    fold_cols.sort(key=fold_idx)
    return fold_cols


def compute_residuals(df, fold_cols):
    """Build a long-form DataFrame of per-double residuals.

    Returns: residuals_df with columns
        double_mutant, single_a, single_b,
        true_residual,
        pred_residual_fold{i} for each detected fold,
        pred_residual_mean (= mean over the per-fold residuals),
        abs_diff (= |true_residual - pred_residual_mean|).
    Also returns n_doubles_skipped (rows whose component singles were missing
    or whose pieces had any NaN).
    """
    # Lookup tables keyed by mutation string.
    pv_lookup = pd.Series(df["property_value"].to_numpy(), index=df["mutation"]).to_dict()
    fold_lookup = {
        col: pd.Series(df[col].to_numpy(), index=df["mutation"]).to_dict()
        for col in fold_cols
    }

    # Per-fold WT prediction. The "raw" residual pred(AB) - pred(A) - pred(B) only
    # equals (pred(AB) - WT) - (pred(A) - WT) - (pred(B) - WT) when pred(WT) = 0.
    # Adding pred(WT) recovers the WT-anchored residual:
    #     pred(AB) - pred(A) - pred(B) + pred(WT).
    # If WT is missing or NaN in a cache (older entries pre WT-merge fix), we fall
    # back to 0.0 — equivalent to assuming the model's WT prediction is zero.
    wt_pred_per_fold = {}
    for col in fold_cols:
        v = fold_lookup[col].get("WT")
        wt_pred_per_fold[col] = 0.0 if (v is None or pd.isna(v)) else float(v)

    double_mask = df["mutation"].astype(str).str.contains("/", na=False)
    doubles = df.loc[double_mask, ["mutation", "property_value", *fold_cols]].copy()

    n_skipped = 0
    records = []
    for row in doubles.itertuples(index=False):
        double_str = row.mutation
        parts = double_str.split("/")
        if len(parts) != 2:
            n_skipped += 1
            continue
        a, b = parts
        if a not in pv_lookup or b not in pv_lookup:
            n_skipped += 1
            continue

        pv_a = pv_lookup[a]
        pv_b = pv_lookup[b]
        pv_ab = row.property_value
        true_resid = pv_ab - pv_a - pv_b

        per_fold_resids = []
        bad = False
        for col in fold_cols:
            fa = fold_lookup[col].get(a)
            fb = fold_lookup[col].get(b)
            fab = getattr(row, col)
            if fa is None or fb is None or pd.isna(fa) or pd.isna(fb) or pd.isna(fab):
                bad = True
                break
            per_fold_resids.append(fab - fa - fb + wt_pred_per_fold[col])
        if bad or pd.isna(true_resid):
            n_skipped += 1
            continue

        per_fold_resids = np.asarray(per_fold_resids, dtype=float)
        pred_resid_mean = float(per_fold_resids.mean()) if per_fold_resids.size else np.nan

        record = {
            "double_mutant": double_str,
            "single_a": a,
            "single_b": b,
            "true_residual": float(true_resid),
            "pred_residual_mean": pred_resid_mean,
            "abs_diff": abs(float(true_resid) - pred_resid_mean) if not np.isnan(pred_resid_mean) else np.nan,
        }
        for i, col in enumerate(fold_cols):
            record[f"pred_residual_fold{i}"] = float(per_fold_resids[i])
        records.append(record)

    return pd.DataFrame.from_records(records), n_skipped


def safe_correlation(x, y, method):
    """Pearson or Spearman with NaN fallbacks for degenerate inputs."""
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


def summarize(residuals_df):
    """Compute the per-cache-entry metric dict from a residuals DataFrame."""
    n = len(residuals_df)
    if n == 0:
        return {
            "n_doubles": 0,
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

    true_arr = residuals_df["true_residual"].to_numpy(dtype=float)
    pred_arr = residuals_df["pred_residual_mean"].to_numpy(dtype=float)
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
    if mae_baseline < BASELINE_MAE_FLOOR:
        skill = float("nan")
    else:
        skill = 1.0 - mae / mae_baseline

    if true_std < STD_FLOOR:
        nrmse_eps = float("nan")
    else:
        nrmse_eps = rmse / true_std

    ss_res = float(np.sum(diffs ** 2))
    ss_tot = float(np.sum((true_arr - true_mean) ** 2))
    if ss_tot < SS_TOT_FLOOR:
        r2_eps = float("nan")
    else:
        r2_eps = 1.0 - ss_res / ss_tot

    # Bias-removed R²: subtract the per-vector means from both predicted and true
    # residuals before scoring. Equivalent to the standard R² applied to mean-
    # centered data, so a constant offset between pred and true is no longer
    # penalized — only the *shape* / dispersion match matters.
    centered_diffs = (pred_arr - pred_mean) - (true_arr - true_mean)
    ss_res_centered = float(np.sum(centered_diffs ** 2))
    if ss_tot < SS_TOT_FLOOR:
        r2_eps_centered = float("nan")
    else:
        r2_eps_centered = 1.0 - ss_res_centered / ss_tot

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


def compute_test_set_correlations(df, min_test_muts):
    """Pearson + Spearman on held-out test mutants (mut_load >= min_test_muts).

    Compares clean ``property_value`` against ``predicted_activity_mean``.
    Returns a metrics dict; values are NaN when there are fewer than 2 valid
    test rows or either vector is constant.
    """
    nan_result = {
        "test_n": 0,
        "test_pearson_r": float("nan"),
        "test_pearson_p": float("nan"),
        "test_spearman_r": float("nan"),
        "test_spearman_p": float("nan"),
    }

    if "mut_load" not in df.columns or "predicted_activity_mean" not in df.columns:
        return nan_result

    test_df = df[df["mut_load"] >= int(min_test_muts)]
    test_df = test_df.dropna(subset=["property_value", "predicted_activity_mean"])
    if len(test_df) < 2:
        return {**nan_result, "test_n": int(len(test_df))}

    true_arr = test_df["property_value"].to_numpy(dtype=float)
    pred_arr = test_df["predicted_activity_mean"].to_numpy(dtype=float)
    pearson_r, pearson_p = safe_correlation(true_arr, pred_arr, "pearson")
    spearman_r, spearman_p = safe_correlation(true_arr, pred_arr, "spearman")

    return {
        "test_n": int(len(test_df)),
        "test_pearson_r": pearson_r,
        "test_pearson_p": pearson_p,
        "test_spearman_r": spearman_r,
        "test_spearman_p": spearman_p,
    }


def metadata_for_residuals_table(index_row):
    """Return the subset of metadata to attach to each per-double residuals row."""
    keep = [
        "dataset_file",
        "sweep",
        "encoding",
        "model",
        "noise_stdev",
        "epi_mean",
        "epi_stdev",
        "replicate",
        "seed",
    ]
    return {k: index_row.get(k) for k in keep if k in index_row}


def process_index(index_path, encoding_name, limit=None, collect_residuals=False):
    """Process one encoding's index.csv. Returns (summary_rows, residuals_frames).

    When ``collect_residuals`` is False (the default), the per-double residual
    frames are not retained — only the summary rows are produced.
    """
    if not index_path.exists():
        print(f"[warn] index missing: {index_path}")
        return [], []

    index_df = pd.read_csv(index_path)
    if limit is not None:
        index_df = index_df.head(limit)

    summary_rows = []
    residuals_frames = []
    n_total = len(index_df)
    print(f"[{encoding_name}] {n_total} cache entries to process")

    for i, row in enumerate(index_df.to_dict(orient="records"), start=1):
        cache_path = Path(row["path"])
        if not cache_path.exists():
            print(f"  [{i}/{n_total}] missing pkl, skipping: {cache_path}")
            continue

        try:
            df = pd.read_pickle(cache_path)
        except Exception as exc:
            print(f"  [{i}/{n_total}] failed to load {cache_path}: {exc}")
            continue

        fold_cols = detect_fold_columns(df)
        if not fold_cols:
            print(f"  [{i}/{n_total}] no predicted_activity_fold* columns in {cache_path}")
            continue

        residuals_df, n_skipped = compute_residuals(df, fold_cols)
        metrics = summarize(residuals_df)

        # Test-set correlations on held-out high-load mutants. Falls back to 3
        # (the train script's default) if min_test_muts is missing from the index.
        min_test_muts = row.get("min_test_muts", 3)
        if pd.isna(min_test_muts):
            min_test_muts = 3
        test_metrics = compute_test_set_correlations(df, min_test_muts)

        summary_row = {k: row.get(k) for k in PRIMARY_METADATA_COLUMNS if k in row}
        # Preserve any extra index columns that aren't in our primary list.
        for k, v in row.items():
            if k not in summary_row:
                summary_row[k] = v
        summary_row["n_folds_detected"] = len(fold_cols)
        summary_row["n_doubles_skipped"] = n_skipped
        summary_row.update(metrics)
        summary_row.update(test_metrics)
        summary_rows.append(summary_row)

        if collect_residuals and not residuals_df.empty:
            metadata = metadata_for_residuals_table(row)
            for k, v in metadata.items():
                residuals_df[k] = v
            residuals_frames.append(residuals_df)

        if i % 25 == 0 or i == n_total:
            print(f"  [{encoding_name}] {i}/{n_total} processed")

    return summary_rows, residuals_frames


def main():
    args = parse_args()

    cache_root = (
        Path(args.cache_root)
        if args.cache_root
        else REPO_ROOT / "data" / "benchmark" / "training_cache" / "multievolve" / SYNTHETIC_DATA_DIRNAME
    )
    summary_out = (
        Path(args.summary_out)
        if args.summary_out
        else REPO_ROOT / "data" / "benchmark" / "training_cache" / "synthetic_data_simulation.csv"
    )
    residuals_out = (
        Path(args.residuals_out)
        if args.residuals_out
        else REPO_ROOT / "data" / "benchmark" / "training_cache" / "synthetic_data_simulation_residuals.parquet"
    )

    encodings = ENCODINGS if args.encoding == "all" else (args.encoding,)
    print(f"Cache root:    {cache_root}")
    print(f"Encodings:     {encodings}")
    print(f"Summary out:   {summary_out}")
    if args.save_residuals:
        print(f"Residuals out: {residuals_out}")
    else:
        print("Residuals out: (skipped — pass --save-residuals to enable)")

    all_summary_rows = []
    all_residuals_frames = []
    for enc in encodings:
        index_path = cache_root / enc / "index.csv"
        rows, frames = process_index(
            index_path, enc, limit=args.limit, collect_residuals=args.save_residuals
        )
        all_summary_rows.extend(rows)
        all_residuals_frames.extend(frames)

    if not all_summary_rows:
        print("No summary rows produced. Nothing to write.")
        return

    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_df = pd.DataFrame(all_summary_rows)
    summary_df.to_csv(summary_out, index=False)
    print(f"[ok] wrote {len(summary_df)} summary rows to {summary_out}")

    if not args.save_residuals:
        return

    if all_residuals_frames:
        residuals_df = pd.concat(all_residuals_frames, ignore_index=True)
        residuals_out.parent.mkdir(parents=True, exist_ok=True)
        residuals_df.to_parquet(residuals_out, index=False)
        print(f"[ok] wrote {len(residuals_df)} per-double residual rows to {residuals_out}")
    else:
        print("[warn] no per-double residuals collected; parquet not written")


if __name__ == "__main__":
    main()
