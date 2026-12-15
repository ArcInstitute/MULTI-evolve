# Paired delta-Spearman on shared multi-mutants.
#
# For each (dataset, model, encoding, epistatic_condition, r_epi, r_add) pairing,
# the test population is FIXED by r_epi's training doubles: it is the set of
# test-set multi-mutants (num_mutations >= 3) whose constituent singles intersect
# the singles found across r_epi's training doubles. On that same population we
# compute Spearman(DMS_score, predicted_activity) under both the r_epi model and
# the additive 0-20 baseline model at replicate r_add. The output column
# `delta_rho = rho_epi - rho_baseline` is what downstream notebooks (a27) plot.
#
# Output:
#   data/benchmark/training_cache/index_processed_d12_paired_spearman_p8_epistasis.csv

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
import scipy.stats as ss


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.append(str(SCRIPT_DIR))

from d8_combined_methods_for_p8_epistasis import (  # noqa: E402
    DATASET_RENAME_DICT,
    MAIN_DIR,
    METHOD_RENAME_DICT,
    STEP1_OUTPUT_DIR,
    average_predictions_across_replicates,
    build_grouped_indexes,
    filter_to_dataset_index,
    load_indexes,
)
from multievolve.utils.epistasis_workflow_utils import (  # noqa: E402
    coalesce_subset_replicate,
    singles_from_training_doubles,
)


DATA_PROCESSING_ID = "d12"
EXPORT_PATH = MAIN_DIR / "training_cache" / f"index_processed_{DATA_PROCESSING_ID}_paired_spearman_p8_epistasis.csv"

ADDITIVE_PERCENTILE_BIN = "0-20"
ADDITIVE_BIN_IDX = 4
ADDITIVE_DATASET_TYPE = "epistasis_bin"
MIN_MUT_LOAD = 3
MIN_PAIRED_N = 3
DEFAULT_WORKERS = 32


def parse_args():
    parser = argparse.ArgumentParser(
        description="Paired delta-Spearman on shared multi-mutants (d12).",
    )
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


def build_csv_path_lookup():
    summary_path = STEP1_OUTPUT_DIR / "all_datasets_dataset_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Could not find step 1 subset summary: {summary_path}")
    df = pd.read_csv(summary_path)
    if "csv_path" not in df.columns:
        raise KeyError(f"step1 summary {summary_path} missing 'csv_path' column")
    lookup = {}
    for _, row in df.iterrows():
        replicate_id = coalesce_subset_replicate(
            row.get("control_replicate"), row.get("matching_replicate"),
        )
        try:
            key = (row["dataset_name"], int(row["bin_idx"]), int(replicate_id))
        except (KeyError, ValueError, TypeError):
            continue
        lookup[key] = row["csv_path"]
    return lookup


def condition_label_for_row(row):
    dataset_type = str(row.get("dataset_type", ""))
    if dataset_type == "random_doubles":
        return "random"
    if dataset_type == ADDITIVE_DATASET_TYPE:
        return str(row.get("percentile_bin"))
    return None


def is_additive_baseline(row):
    return (
        str(row.get("dataset_type", "")) == ADDITIVE_DATASET_TYPE
        and str(row.get("percentile_bin", "")) == ADDITIVE_PERCENTILE_BIN
        and int(row.get("bin_idx", -1)) == ADDITIVE_BIN_IDX
    )


def filter_shared_multimutants(test_result, singles, min_mut_load=MIN_MUT_LOAD):
    if test_result is None or len(test_result) == 0 or not singles:
        return test_result.iloc[0:0].copy() if test_result is not None else pd.DataFrame(
            columns=["mutant", "DMS_score", "activity"]
        )
    df = test_result
    if "num_mutations" not in df.columns:
        df = df.copy()
        df["num_mutations"] = df["mutant"].astype(str).apply(
            lambda x: len(x.replace(":", "/").split("/"))
        )
    df = df[df["num_mutations"] >= min_mut_load]

    def has_shared_single(m):
        parts = str(m).replace(":", "/").split("/")
        return any(p in singles for p in parts)

    df = df[df["mutant"].apply(has_shared_single)]
    df = df.dropna(subset=["DMS_score", "activity"])
    return df.copy()


def compute_spearman(values_true, values_pred):
    if len(values_true) < MIN_PAIRED_N:
        return np.nan, np.nan
    res = ss.spearmanr(values_true, values_pred)
    rho = float(res.correlation) if res.correlation is not None else np.nan
    pval = float(res.pvalue) if res.pvalue is not None else np.nan
    return rho, pval


def process_triple(args):
    grouped_subset, csv_path_lookup = args
    rows_out = []

    if grouped_subset.empty:
        return rows_out

    baseline_rows = []
    epi_rows = []
    for _, r in grouped_subset.iterrows():
        if is_additive_baseline(r):
            baseline_rows.append(r)
        else:
            cond = condition_label_for_row(r)
            if cond is None:
                continue
            epi_rows.append((cond, r))

    if not baseline_rows or not epi_rows:
        return rows_out

    baseline_pred_by_rep = {}
    for r in baseline_rows:
        rep = int(r["control_replicate"])
        df = average_predictions_across_replicates(r["replicate_paths"])
        if df is None or df.empty:
            continue
        df = df[["mutant", "DMS_score", "activity"]].copy()
        baseline_pred_by_rep[rep] = df

    if not baseline_pred_by_rep:
        return rows_out

    for cond, r in epi_rows:
        r_epi = int(r["control_replicate"])
        epi_df = average_predictions_across_replicates(r["replicate_paths"])
        if epi_df is None or epi_df.empty:
            continue
        epi_df = epi_df[["mutant", "DMS_score", "activity"]].copy()

        csv_path = csv_path_lookup.get(
            (r["dataset_name"], int(r["bin_idx"]), r_epi)
        )
        if csv_path is None:
            continue
        csv_path = Path(csv_path)
        if not csv_path.exists():
            continue
        singles = singles_from_training_doubles(csv_path)
        n_singles = len(singles)
        if n_singles == 0:
            continue

        epi_filtered = filter_shared_multimutants(epi_df, singles)
        n_test_set = len(epi_filtered)
        if n_test_set == 0:
            continue
        epi_filtered = epi_filtered.rename(columns={"activity": "activity_epi"})

        for r_add, baseline_df in baseline_pred_by_rep.items():
            paired = epi_filtered.merge(
                baseline_df.rename(columns={"activity": "activity_baseline"})[["mutant", "activity_baseline"]],
                on="mutant",
                how="inner",
            ).dropna(subset=["DMS_score", "activity_epi", "activity_baseline"])
            n_paired = len(paired)

            if n_paired < MIN_PAIRED_N:
                rho_epi, p_epi = np.nan, np.nan
                rho_baseline, p_baseline = np.nan, np.nan
            else:
                rho_epi, p_epi = compute_spearman(paired["DMS_score"].values, paired["activity_epi"].values)
                rho_baseline, p_baseline = compute_spearman(paired["DMS_score"].values, paired["activity_baseline"].values)

            delta_rho = rho_epi - rho_baseline if (not np.isnan(rho_epi) and not np.isnan(rho_baseline)) else np.nan

            rows_out.append({
                "method": r.get("method"),
                "dataset_name": r["dataset_name"],
                "encoding": r["encoding"],
                "model": r["model"],
                "condition": cond,
                "dataset_type": r.get("dataset_type"),
                "percentile_bin": r.get("percentile_bin"),
                "bin_idx": int(r["bin_idx"]),
                "r_epi": r_epi,
                "r_add": int(r_add),
                "n_shared_singles": int(n_singles),
                "n_multimutants_test_set": int(n_test_set),
                "n_multimutants_paired": int(n_paired),
                "rho_epi": rho_epi,
                "pvalue_epi": p_epi,
                "rho_baseline": rho_baseline,
                "pvalue_baseline": p_baseline,
                "delta_rho": delta_rho,
            })

    return rows_out


def main():
    args = parse_args()

    indexes = load_indexes()
    indexes = filter_to_dataset_index(indexes, args.dataset_index)
    if indexes.empty:
        raise ValueError("No cache rows match the requested filter.")

    grouped = build_grouped_indexes(indexes)
    csv_path_lookup = build_csv_path_lookup()

    triple_keys = ["dataset_name", "encoding", "model"]
    triples = []
    for _, sub in grouped.groupby(triple_keys, dropna=False):
        triples.append(sub.reset_index(drop=True))

    print(f"Processing {len(triples)} (dataset, encoding, model) triples")

    work = [(t, csv_path_lookup) for t in triples]
    max_workers = min(args.workers, len(work)) if work else 1

    all_rows = []
    if max_workers <= 1:
        for w in work:
            all_rows.extend(process_triple(w))
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(process_triple, w) for w in work]
            for future in futures:
                all_rows.extend(future.result())

    export = pd.DataFrame(all_rows)
    if export.empty:
        print("No pairings produced; writing empty CSV.")
    else:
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
