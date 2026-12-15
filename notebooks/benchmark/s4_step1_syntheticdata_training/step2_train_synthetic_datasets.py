"""Train Ridge / FCNN models on each synthetic dataset and cache predictions.

For every CSV listed in ``data/synthetic_data/manifest.csv``:
  - build a MutLoadProteinSplitter (max_train_muts=2, min_test_muts=3, k_folds=5)
  - train four (encoding × model) combos with eval=False:
      * onehot   + RidgeCV
      * indicator + RidgeCV
      * onehot   + FCNN
      * indicator + FCNN
  - predict on every variant in the dataset (train mutants with mut_load <=
    max_train_muts AND held-out test mutants with mut_load >= min_test_muts)
    using each fold's model
  - store one DataFrame per (dataset, encoding, model) combo in TrainingCache

Each cached DataFrame's columns are, in order:
  mutation, mut_load, noisy_property_value, property_value,
  predicted_activity_fold0, ..., predicted_activity_fold{k-1},
  predicted_activity_mean

``mut_load`` lets downstream code recover the train/test partition:
rows with mut_load <= max_train_muts (= 2) were used for fold training,
rows with mut_load >= min_test_muts (= 3) were held out from every fold.

Cache layout:
  data/benchmark/training_cache/multievolve/synthetic_data/{encoding}/

Running in parallel across multiple GPUs:
  Split the manifest into N contiguous batches with --num-batches N, then
  launch one process per GPU pinning a different batch index:

      CUDA_VISIBLE_DEVICES=0 python step2_train_synthetic_datasets.py --num-batches 10 --batch-index 0 &
      CUDA_VISIBLE_DEVICES=1 python step2_train_synthetic_datasets.py --num-batches 10 --batch-index 1 &
      ...

  Batches operate on disjoint manifest rows, so no two processes train the
  same model. ``TrainingCache`` serializes index.csv writes via fcntl, so
  parallel writes to the shared cache directories are safe.
"""
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from multievolve.splitters import MutLoadProteinSplitter
from multievolve.utils.benchmark_utils import TrainingCache
from multievolve.utils.epistasis_workflow_utils import (
    _predict_sequences,
    train_fcn_ensemble_from_folds,
    train_fcn_indicator_ensemble_from_folds,
    train_ridge_indicator_ensemble_from_folds,
    train_ridge_ensemble_from_folds,
)


SYNTHETIC_DATA_DIRNAME = "synthetic_data"
PROTEIN_LENGTH = 100
WT_FASTA_STEM = f"synthetic_protein_len{PROTEIN_LENGTH}"

DEFAULT_FCN_CONFIG = {
    "layer_size": 100,
    "num_layers": 2,
    "learning_rate": 1e-3,
    "batch_size": 8,
    "optimizer": "adam",
    "epochs": 300,
}

TRAINING_CONFIG = {
    "csv_has_header": True,
    "splitter_use_cache": True,
    "featurizer_use_cache": False,
    "model_use_cache": True,
    "scale_targets": False,
    "val_split": 0.0,
    "k_folds": 5,
    "max_train_muts": 2,
    "min_test_muts": 3,
    "prediction_batch_size": 50000,
}

RIDGE_CONFIG = {
    "reg_coef_list": [1e-1, 1e0, 1e1, 1e2, 1e3],
}

# (label, encoding, cache_model_name, training_function, requires_fcn_config)
MODEL_SPECS = [
    ("ridge", "onehot", "RidgeCV", train_ridge_ensemble_from_folds, False),
    ("indicator_ridge", "indicator", "RidgeCV", train_ridge_indicator_ensemble_from_folds, False),
    ("fcn", "onehot", "FCNN", train_fcn_ensemble_from_folds, True),
    ("fcn_indicator", "indicator", "FCNN", train_fcn_indicator_ensemble_from_folds, True),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Override path to the synthetic dataset manifest.csv.",
    )
    parser.add_argument(
        "--num-batches",
        type=int,
        default=1,
        help="Total number of contiguous batches to split the manifest into "
             "(use with --batch-index to run one batch per process / GPU).",
    )
    parser.add_argument(
        "--batch-index",
        type=int,
        default=0,
        help="0-based index of the batch this process should run "
             "(must satisfy 0 <= batch-index < num-batches).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="After batch slicing, run only the first N rows (smoke-testing).",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="After batch slicing, skip the first N rows before running (resume).",
    )
    return parser.parse_args()


def slice_manifest_batch(manifest, num_batches, batch_index):
    """Return the contiguous slice of ``manifest`` for this batch.

    Splits ``manifest`` into ``num_batches`` contiguous chunks of as-equal
    size as possible (extra rows go to the first ``len % num_batches``
    chunks). Returns (sub_manifest, start_idx, end_idx) where the slice is
    half-open [start_idx, end_idx).
    """
    if num_batches < 1:
        raise ValueError(f"--num-batches must be >= 1 (got {num_batches})")
    if not (0 <= batch_index < num_batches):
        raise ValueError(
            f"--batch-index must satisfy 0 <= batch-index < num-batches "
            f"(got batch-index={batch_index}, num-batches={num_batches})"
        )

    n = len(manifest)
    base = n // num_batches
    remainder = n % num_batches
    # Each of the first `remainder` batches gets one extra row.
    bounds = [i * base + min(i, remainder) for i in range(num_batches + 1)]
    start = bounds[batch_index]
    end = bounds[batch_index + 1]
    return manifest.iloc[start:end].reset_index(drop=True), start, end


def cache_keys_for(row, encoding, cache_model_name):
    return {
        "method": "MULTI-evolve",
        "dataset_group": SYNTHETIC_DATA_DIRNAME,
        "dataset_file": str(row.file),
        "sweep": str(row.sweep),
        "encoding": str(encoding),
        "model": str(cache_model_name),
        "noise_stdev": float(row.noise_stdev),
        "epi_mean": float(row.epi_mean),
        "epi_stdev": float(row.epi_stdev),
        "replicate": int(row.replicate),
        "seed": int(row.seed),
        "max_train_muts": int(TRAINING_CONFIG["max_train_muts"]),
        "min_test_muts": int(TRAINING_CONFIG["min_test_muts"]),
        "k_folds": int(TRAINING_CONFIG["k_folds"]),
    }


def build_prediction_dataframe(df_raw, splitter, models, batch_size):
    """Predict on every variant in splitter.data, then attach to df_raw row order.

    Every row of splitter.data is scored by every fold's model — this
    includes both the train mutants (mut_load <= max_train_muts) used to fit
    the folds and the held-out test mutants (mut_load >= min_test_muts).

    Output column order: mutation, mut_load, noisy_property_value,
    property_value, predicted_activity_fold{0..k-1}, predicted_activity_mean.
    """
    seq_col = 0 if 0 in splitter.data.columns else "0"
    sequences = splitter.data[seq_col].astype(str).tolist()
    mutations = splitter.data["muts"].astype(str).tolist()
    mut_loads = splitter.data["mut_load"].astype(int).tolist()

    fold_preds = np.array([
        _predict_sequences(model, sequences, batch_size=batch_size)
        for model in models
    ])  # shape: (n_folds, n_variants)

    pred_lookup = pd.DataFrame({"mutation": mutations, "mut_load": mut_loads})
    # MutLoadProteinSplitter stores the WT row with muts == "" — remap it back to "WT"
    # so the merge against df_raw (which uses "WT") attaches the prediction correctly.
    pred_lookup["mutation"] = pred_lookup["mutation"].replace({"": "WT"})
    for fold_idx in range(fold_preds.shape[0]):
        pred_lookup[f"predicted_activity_fold{fold_idx}"] = fold_preds[fold_idx]
    pred_lookup["predicted_activity_mean"] = fold_preds.mean(axis=0)
    pred_lookup = pred_lookup.drop_duplicates(subset="mutation", keep="first")

    output = df_raw.merge(pred_lookup, on="mutation", how="left")

    fold_cols = [f"predicted_activity_fold{f}" for f in range(fold_preds.shape[0])]
    ordered_cols = [
        "mutation",
        "mut_load",
        "noisy_property_value",
        "property_value",
        *fold_cols,
        "predicted_activity_mean",
    ]
    return output[ordered_cols]


def run_dataset(row, synthetic_data_dir, wt_file, caches):
    csv_path = synthetic_data_dir / row.file
    df_raw = pd.read_csv(csv_path)

    protein_name = f"benchmark/multievolve/{SYNTHETIC_DATA_DIRNAME}/{Path(row.file).stem}"

    # BaseSplitter renames the first two columns positionally to 0/1, so the CSV's
    # `mutation` (col 0) becomes sequences and `noisy_property_value` (col 1) becomes
    # the training label. `property_value` (clean labels) tags along inside
    # splitter.data but is never touched by featurizers or the trainers used here.
    splitter = MutLoadProteinSplitter(
        protein_name,
        str(csv_path),
        wt_file,
        csv_has_header=TRAINING_CONFIG["csv_has_header"],
        use_cache=TRAINING_CONFIG["splitter_use_cache"],
        y_scaling=TRAINING_CONFIG["scale_targets"],
        val_split=TRAINING_CONFIG["val_split"],
    )
    splitter.split_data(
        max_train_muts=TRAINING_CONFIG["max_train_muts"],
        min_test_muts=TRAINING_CONFIG["min_test_muts"],
        k_folds=TRAINING_CONFIG["k_folds"],
    )
    folds = splitter.folds
    if not folds:
        raise RuntimeError(f"MutLoadProteinSplitter produced no folds for {row.file}")

    for label, encoding, cache_model_name, train_fn, requires_fcn_cfg in MODEL_SPECS:
        keys = cache_keys_for(row, encoding, cache_model_name)
        if caches[encoding].get(keys) is not None:
            print(f"  [skip] {label:>16} (cached)  {row.file}")
            continue

        if requires_fcn_cfg:
            result = train_fn(
                protein_name=protein_name,
                folds=folds,
                training_config=TRAINING_CONFIG,
                fcn_config=DEFAULT_FCN_CONFIG,
            )
        else:
            result = train_fn(
                protein_name=protein_name,
                folds=folds,
                training_config=TRAINING_CONFIG,
                ridge_config=RIDGE_CONFIG,
            )

        output = build_prediction_dataframe(
            df_raw=df_raw,
            splitter=splitter,
            models=result["models"],
            batch_size=TRAINING_CONFIG["prediction_batch_size"],
        )
        caches[encoding].set(keys, output)
        print(f"  [done] {label:>16}  rows={len(output)}  {row.file}")


def main():
    args = parse_args()

    synthetic_data_dir = REPO_ROOT / "data" / SYNTHETIC_DATA_DIRNAME
    cache_root = (
        REPO_ROOT / "data" / "benchmark" / "training_cache" / "multievolve" / SYNTHETIC_DATA_DIRNAME
    )

    manifest_path = Path(args.manifest) if args.manifest else synthetic_data_dir / "manifest.csv"
    manifest = pd.read_csv(manifest_path)
    n_full = len(manifest)

    if args.num_batches > 1 or args.batch_index != 0:
        manifest, batch_start, batch_end = slice_manifest_batch(
            manifest, args.num_batches, args.batch_index
        )
        print(
            f"Batch {args.batch_index + 1}/{args.num_batches}: "
            f"manifest rows [{batch_start}, {batch_end}) of {n_full}  "
            f"({len(manifest)} datasets)"
        )

    if args.start:
        manifest = manifest.iloc[args.start:].reset_index(drop=True)
    if args.limit is not None:
        manifest = manifest.head(args.limit)

    wt_file = str(synthetic_data_dir / f"{WT_FASTA_STEM}.fasta")
    if not Path(wt_file).exists():
        raise FileNotFoundError(
            f"WT FASTA missing at {wt_file}. Run step1_generate_synthetic_datasets.ipynb first."
        )

    encodings = sorted({spec[1] for spec in MODEL_SPECS})
    caches = {enc: TrainingCache(cache_root / enc) for enc in encodings}
    print(f"Cache root: {cache_root}")
    for enc in encodings:
        print(f"  {enc} cache: {caches[enc].dir}")

    n_total = len(manifest)
    for i, row in enumerate(manifest.itertuples(index=False), start=1):
        print(f"[{i}/{n_total}] {row.file}")
        run_dataset(row, synthetic_data_dir, wt_file, caches)


if __name__ == "__main__":
    main()
