# Single-subset variant of step3_p8_hyperparameter_tuning_train-FCNN-indicator.py.
# Runs HP tuning for exactly one (dataset_index, subset_slug) pair, so a slurm
# array can submit one job per subset and avoid the 24h wall.
#
# IndicatorFeaturizer is fit per training fold (its feature set depends on the
# mutations observed in the training split), so we call run_nn_model_experiments
# once per fold with a fold-specific featurizer.
#
# Arguments:
#   dataset_index: Dataset index in data/benchmark/dataset_summary.csv.
#   subset_slug:   subset_slug from the step 1 subset summary (e.g. bin_60_80_rep_5).

from pathlib import Path
import argparse
import sys

from multievolve.splitters import *
from multievolve.featurizers import *
from multievolve.predictors import *
from multievolve.proposers import *
from multievolve.utils import *


def parse_args():
    parser = argparse.ArgumentParser(description="HP-tune FCNN (indicator) on a single (dataset_index, subset_slug) pair.")
    parser.add_argument("dataset_index", type=int, help="Dataset index in data/benchmark/dataset_summary.csv.")
    parser.add_argument("subset_slug", type=str, help="subset_slug from the step 1 subset summary.")
    return parser.parse_args()


if __name__ == "__main__":

    args = parse_args()
    dataset_index = args.dataset_index
    subset_slug = args.subset_slug

    cache_dir = "p8_hyperparameter_tuning"
    encoding = "indicator"

    main_dir = "../../../data/benchmark/"
    seq_dir = os.path.join(main_dir, "sequences/")
    epistasis_subset_dir = os.path.join(main_dir, "epistasis_subsets/")
    step1_output_dir = os.path.join(epistasis_subset_dir, "step1_generate_epistatic_filtered_subsets/")

    summary = pd.read_csv(os.path.join(main_dir, "dataset_summary.csv"))
    subset_summary = pd.read_csv(os.path.join(step1_output_dir, "all_datasets_dataset_summary.csv"))

    target_row = summary.iloc[dataset_index]
    dataset_name, _, sequence = receive_dataset_vars(target_row)
    wt_file = retrieve_wt_file(dataset_name, seq_dir, sequence)

    matches = subset_summary[
        (subset_summary["dataset_index"] == dataset_index)
        & (subset_summary["subset_slug"] == subset_slug)
    ]
    if matches.empty:
        raise ValueError(
            f"No subset found for dataset_index={dataset_index} ({dataset_name}), "
            f"subset_slug={subset_slug!r}."
        )
    if len(matches) > 1:
        raise ValueError(
            f"Multiple subsets matched dataset_index={dataset_index} ({dataset_name}), "
            f"subset_slug={subset_slug!r}; expected exactly one."
        )

    row = matches.iloc[0]
    dataset_path = row["csv_path"]

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Missing step 1 subset CSV: {dataset_path}")

    protein_name = os.path.join(
        f"benchmark/multievolve/{cache_dir}",
        f"{dataset_name}_epistasis_{subset_slug}",
    )

    splitter = MutLoadProteinSplitter(
        protein_name,
        dataset_path,
        wt_file,
        csv_has_header=True,
        use_cache=True,
        y_scaling=True,
        val_split=0.15,
    )
    splitter.split_data(max_train_muts=2, min_test_muts=3, k_folds=5)

    models = [Fcn]

    for fold_splitter in splitter.folds:
        feature = IndicatorFeaturizer(splitter=fold_splitter, protein=protein_name, use_cache=False)

        run_nn_model_experiments(
            [fold_splitter],
            [feature],
            models,
            experiment_name=f"{dataset_name}_{subset_slug}_{cache_dir}_{encoding}_v3",
            use_cache=True,
            sweep_depth="custom",
            search_method="grid",
            count=1,
            show_plots=False,
            run_eval=False,
        )
