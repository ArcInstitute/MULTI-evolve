from itertools import combinations
from copy import deepcopy
import os
import pickle

import numpy as np
import pandas as pd

from multievolve.featurizers import IndicatorFeaturizer, OneHotFeaturizer
from multievolve.predictors import Fcn, RidgeCVRegressor
from multievolve.splitters import KFoldProteinSplitter, MutLoadProteinSplitter


AMINO_ACIDS = [
    "A", "C", "D", "E", "F", "G", "H", "I", "K", "L",
    "M", "N", "P", "Q", "R", "S", "T", "V", "W", "Y",
]

DEFAULT_PLOT_TITLE_FONTSIZE = 7
DEFAULT_PLOT_LABEL_FONTSIZE = 7
DEFAULT_PLOT_TICK_FONTSIZE = 6


class SyntheticProteinDataset:
    """
    Create a synthetic zero-noise protein assay dataset from an alanine wild-type sequence.

    property_value is stored as log2 fold-change relative to WT, so WT == 0.0.
    """

    def __init__(
        self,
        protein_length: int,
        n_single_mutations: int = 15,
        seed: int = 42,
        single_mutant_max_fold: float = 3.0,
    ):
        if single_mutant_max_fold < 1.0:
            raise ValueError("single_mutant_max_fold must be >= 1.0.")

        self.protein_length = protein_length
        self.n_single_mutations = n_single_mutations
        self.seed = seed
        self.single_mutant_max_fold = single_mutant_max_fold
        self.wt_sequence = "A" * protein_length
        self.rng = np.random.default_rng(seed)
        self.all_single_mutations = self._generate_all_single_mutations()

        if n_single_mutations > len(self.all_single_mutations):
            raise ValueError(
                f"n_single_mutations={n_single_mutations} exceeds the "
                f"{len(self.all_single_mutations)} available single mutants."
            )

        sampled_mutations = self.rng.choice(
            self.all_single_mutations,
            size=n_single_mutations,
            replace=False,
        ).tolist()
        fold_change_values = np.linspace(1.0, single_mutant_max_fold, n_single_mutations)
        log2_activity_values = np.log2(fold_change_values)
        self.single_mutation_effects = dict(zip(sampled_mutations, log2_activity_values))
        self.data = pd.DataFrame(
            {
                "mutation": ["WT", *sampled_mutations],
                "property_value": [0.0, *log2_activity_values],
                "round": 0,
            }
        )

    def _generate_all_single_mutations(self) -> list[str]:
        return [
            f"{wt}{pos + 1}{mt}"
            for pos, wt in enumerate(self.wt_sequence)
            for mt in AMINO_ACIDS
            if mt != wt
        ]

    def add_additive_double_mutants(
        self,
        round_value: int = 1,
        epistasis_count: int | None = None,
        epistasis_fraction: float | None = None,
        epistasis_fold_increase: float = 1.0,
    ) -> pd.DataFrame:
        """Add doubles whose property_value is the additive sum of single-mutant log2 effects.

        The legacy epistasis-injection arguments (``epistasis_count`` /
        ``epistasis_fraction`` / ``epistasis_fold_increase``) are retained for backward
        compatibility but are no longer the recommended path; prefer
        :meth:`add_gaussian_epistasis`. ``epistasis_fold_increase`` is interpreted in
        fold-change space and converted to a log2 additive shift internally.
        """
        if epistasis_count is not None and epistasis_fraction is not None:
            raise ValueError("Specify only one of epistasis_count or epistasis_fraction.")
        if epistasis_count is not None and epistasis_count < 0:
            raise ValueError("epistasis_count must be non-negative.")
        if epistasis_fraction is not None and not (0 <= epistasis_fraction <= 1):
            raise ValueError("epistasis_fraction must be between 0 and 1 inclusive.")
        if epistasis_fold_increase <= 0:
            raise ValueError("epistasis_fold_increase must be > 0.")

        double_mutant_rows = []
        for mutation_a, mutation_b in combinations(self.single_mutation_effects, 2):
            if self._mutation_position(mutation_a) == self._mutation_position(mutation_b):
                continue

            # Canonicalize the pair string: smaller position first. The downstream
            # splitter normalizes to this order anyway, so emitting the canonical
            # form here keeps the saved CSV strings consistent with cache lookups.
            first, second = sorted(
                (mutation_a, mutation_b), key=self._mutation_position
            )

            additive_log2_activity = (
                self.single_mutation_effects[first]
                + self.single_mutation_effects[second]
            )
            double_mutant_rows.append(
                {
                    "mutation": f"{first}/{second}",
                    "property_value": additive_log2_activity,
                    "round": round_value,
                }
            )

        if not double_mutant_rows:
            return self.data

        n_double = len(double_mutant_rows)
        if epistasis_count is not None:
            n_epistatic = min(epistasis_count, n_double)
        elif epistasis_fraction is not None:
            n_epistatic = int(np.round(epistasis_fraction * n_double))
            n_epistatic = min(max(n_epistatic, 0), n_double)
        else:
            n_epistatic = 0

        if n_epistatic > 0:
            epistatic_indices = self.rng.choice(n_double, size=n_epistatic, replace=False)
            log2_increase = float(np.log2(epistasis_fold_increase))
            for idx in epistatic_indices:
                double_mutant_rows[idx]["property_value"] += log2_increase

        double_mutants = pd.DataFrame(double_mutant_rows)
        self.data = pd.concat([self.data, double_mutants], ignore_index=True)
        return self.data

    def add_gaussian_epistasis(
        self,
        mean: float = 0.0,
        stdev: float = 1.0,
        round_value: int = 1,
        target: str | None = None,
    ) -> pd.DataFrame:
        """Add Gaussian epistatic residuals (in log2 fold-change units) to selected rows.

        For each selected row, draw ``r ~ Normal(mean, stdev)`` and add ``r`` to
        ``property_value``. A draw of 1.0 shifts the row by +1 in log2 space (= 2×
        in fold-change).

        Row selection:
        - ``target='doubles'``   → rows with ``round == 1``.
        - ``target='multimutants'`` → rows with ``round >= 2``.
        - ``target='all'``       → all non-WT rows.
        - ``target=None``        → rows with ``round == round_value`` (legacy default).
        """
        if stdev < 0:
            raise ValueError("stdev must be non-negative.")

        if target is None:
            mask = self.data["round"] == round_value
        elif target == "doubles":
            mask = self.data["round"] == 1
        elif target == "multimutants":
            mask = self.data["round"] >= 2
        elif target == "all":
            mask = self.data["mutation"] != "WT"
        else:
            raise ValueError(
                f"Unknown target={target!r}; expected one of "
                "'doubles', 'multimutants', 'all', or None."
            )

        n = int(mask.sum())
        if n == 0:
            return self.data

        residuals = self.rng.normal(loc=mean, scale=stdev, size=n)
        self.data.loc[mask, "property_value"] = (
            self.data.loc[mask, "property_value"].to_numpy() + residuals
        )
        return self.data

    def add_multimutants(
        self,
        n: int = 200,
        trust_radius: int = 7,
        min_load: int = 3,
        round_value: int = 2,
        max_resample_attempts: int = 50,
    ) -> pd.DataFrame:
        """Add multi-mutants (3..trust_radius mutations each) composed of existing singles.

        The budget ``n`` is split evenly across mutational loads in
        ``range(min_load, trust_radius + 1)``. Each multi-mutant samples ``k`` distinct
        single mutations whose positions are all distinct, and its activity is built as

            property_value = sum(single_effects) + sum(pair_epistasis over C(k,2) pairs)

        where ``pair_epistasis`` is the residual already encoded in the corresponding
        round=1 double mutant (i.e. ``double.property_value − (single_a + single_b)``).
        Requires that doubles have already been generated via
        :meth:`add_additive_double_mutants` (typically followed by
        :meth:`add_gaussian_epistasis` on the doubles).
        """
        if n < 0:
            raise ValueError("n must be non-negative.")
        if trust_radius < min_load:
            raise ValueError(
                f"trust_radius={trust_radius} must be >= min_load={min_load}."
            )
        if min_load < 2:
            raise ValueError("min_load must be >= 2.")

        loads = list(range(min_load, trust_radius + 1))
        per_load = n // len(loads)
        remainder = n - per_load * len(loads)
        if remainder:
            print(
                f"[add_multimutants] dropping {remainder} variant(s) so the budget "
                f"splits evenly across {len(loads)} loads ({per_load} per load)."
            )
        if per_load == 0:
            return self.data

        doubles = self.data[self.data["round"] == 1]
        if doubles.empty:
            raise ValueError(
                "add_multimutants requires existing double mutants (round==1). "
                "Call add_additive_double_mutants (and optionally add_gaussian_epistasis) first."
            )

        pair_epistasis: dict[frozenset, float] = {}
        for mut_string, value in zip(doubles["mutation"], doubles["property_value"]):
            a, b = mut_string.split("/")
            additive = (
                self.single_mutation_effects[a] + self.single_mutation_effects[b]
            )
            pair_epistasis[frozenset((a, b))] = float(value) - additive

        single_mutations = list(self.single_mutation_effects.keys())
        if trust_radius > len(single_mutations):
            raise ValueError(
                f"trust_radius={trust_radius} exceeds the number of available "
                f"single mutations ({len(single_mutations)})."
            )

        new_rows = []
        seen_keys: set[tuple[str, ...]] = set()
        for k in loads:
            drawn = 0
            attempts = 0
            while drawn < per_load:
                if attempts > per_load * max_resample_attempts:
                    raise RuntimeError(
                        f"Could not sample {per_load} unique multi-mutants for "
                        f"load={k} after {attempts} attempts; consider lowering n "
                        "or increasing n_single_mutations."
                    )
                attempts += 1

                candidate = self.rng.choice(
                    single_mutations, size=k, replace=False
                ).tolist()
                positions = [self._mutation_position(m) for m in candidate]
                if len(set(positions)) != k:
                    continue

                ordered = sorted(candidate, key=self._mutation_position)
                key = tuple(ordered)
                if key in seen_keys:
                    continue
                seen_keys.add(key)

                additive = sum(self.single_mutation_effects[m] for m in ordered)
                pair_sum = 0.0
                for a, b in combinations(ordered, 2):
                    pair_sum += pair_epistasis[frozenset((a, b))]

                new_rows.append(
                    {
                        "mutation": "/".join(ordered),
                        "property_value": additive + pair_sum,
                        "round": round_value,
                    }
                )
                drawn += 1

        if not new_rows:
            return self.data

        self.data = pd.concat(
            [self.data, pd.DataFrame(new_rows)], ignore_index=True
        )
        return self.data

    def add_assay_noise(
        self,
        noise_stdev: float = 0.10,
        activity_column: str = "property_value",
        noisy_activity_column: str | None = None,
    ) -> pd.DataFrame:
        """Add additive Gaussian noise (in log2 fold-change units) to every non-WT row.

        With ``property_value`` already in log2 space, additive Gaussian noise is the
        natural analog to multiplicative noise on raw fold-change values. The WT row is
        anchored at 0.0 in the output column to mimic WT-normalized assay readouts.
        """
        if noise_stdev < 0:
            raise ValueError("noise_stdev must be non-negative.")

        output_column = noisy_activity_column or activity_column
        noise = self.rng.normal(loc=0.0, scale=noise_stdev, size=len(self.data))
        self.data[output_column] = self.data[activity_column] + noise
        self.data.loc[self.data["mutation"] == "WT", output_column] = 0.0
        return self.data

    @staticmethod
    def _mutation_position(mutation: str) -> int:
        return int(mutation[1:-1])

# VALIDATED - builds k fold splitter for manuscript proteins
def build_splitter(protein_name, data_config, training_config):
    data_config = deepcopy(data_config)
    training_config = deepcopy(training_config)

    required_data_keys = ["wt_files", "training_dataset_fname"]
    missing_keys = [key for key in required_data_keys if key not in data_config]
    if missing_keys:
        raise ValueError(f"Missing required data_config keys: {missing_keys}")

    splitter = KFoldProteinSplitter(
        protein_name,
        data_config["training_dataset_fname"],
        data_config["wt_files"],
        csv_has_header=data_config.get("csv_has_header", True),
        use_cache=training_config.get("splitter_use_cache", True),
        y_scaling=training_config.get("scale_targets", False),
        val_split=training_config.get("val_split"),
    )
    return splitter

# VALIDATED - builds k fold splitter for manuscript proteins with splits
def build_splitter_with_splits(protein_name, data_config, training_config):
    splitter = build_splitter(protein_name, data_config, training_config)
    splits = splitter.generate_splits(n_splits=training_config.get("n_splits", 5))
    return splitter, splits

# VALIDATED - loads the best FCNN config for a (dataset, subset, encoding) condition
def load_fcn_config_for_subset(
    training_configs,
    dataset_name,
    subset_slug,
    feature,
    layer_size=100,
    optimizer="adam",
    epochs=300,
):
    """Look up the best FCNN config for a (dataset, subset, encoding) triple.

    `training_configs` is the dataframe written by the per-subset extract notebook
    (`step4_p8_hyperparameter_tuning_extract_best_models-FCNN.ipynb`). It contains a
    `subset_slug` column in addition to DMS_id and Feature.
    """
    if "subset_slug" not in training_configs.columns:
        raise ValueError(
            "training_configs is missing the 'subset_slug' column expected for the per-subset HP extract."
        )

    condition = (
        (training_configs["DMS_id"] == dataset_name)
        & (training_configs["subset_slug"] == subset_slug)
        & (training_configs["Feature"] == feature)
    )
    matched = training_configs[condition]

    if matched.empty:
        raise ValueError(
            "Could not find FCNN training config for "
            f"dataset='{dataset_name}', subset='{subset_slug}', feature='{feature}'."
        )

    row = matched.iloc[0]
    return {
        "layer_size": layer_size,
        "num_layers": int(row["num_layers"]),
        "learning_rate": float(row["learning_rate"]),
        "batch_size": int(row["batch_size"]),
        "optimizer": optimizer,
        "epochs": epochs,
    }


# VALIDATED - builds mutload splitter 
def build_mutload_splitter_with_folds(protein_name, training_dataset_fname, wt_file, training_config):
    training_config = deepcopy(training_config)
    n_splits = training_config.get("k_folds", training_config.get("n_splits", 5))

    splitter = MutLoadProteinSplitter(
        protein_name,
        training_dataset_fname,
        wt_file,
        csv_has_header=training_config.get("csv_has_header", True),
        use_cache=training_config.get("splitter_use_cache", True),
        y_scaling=training_config.get("scale_targets", True),
        val_split=training_config.get("val_split", 0.15),
    )
    splitter.split_data(
        max_train_muts=training_config.get("max_train_muts", 2),
        min_test_muts=training_config.get("min_test_muts", 3),
        k_folds=n_splits,
    )

    folds = getattr(splitter, "folds", None)
    if folds is None or len(folds) == 0:
        raise ValueError("MutLoadProteinSplitter did not generate folds. Check val_split and k_folds settings.")

    test_prediction_df = build_mutload_test_df(splitter)
    return splitter, folds, test_prediction_df

# VALIDATED - builds ridge predictor for each fold, since ridgecvregressor doesn't save models automatically
class _FoldRidgePredictor:
    """Pairs a fitted sklearn Ridge model with its featurizer and exposes ``.predict(sequences)``."""

    def __init__(self, model, featurizer, file_attrs=None):
        self.model = model
        self.featurizer = featurizer
        self.file_attrs = dict(file_attrs) if file_attrs else {}

    def predict(self, sequences):
        X = self.featurizer.featurize(sequences)
        X = X.reshape(X.shape[0], -1)
        return self.model.predict(X)

# VALIDATED 
def _ridge_fold_model_path(fold_splitter, featurizer, model_label="Ridge"):
    """Mirror BaseRegressor's on-disk convention so cached ridge folds live alongside FCN .pth files."""
    model_dir = os.path.join(
        fold_splitter.file_attrs["dataset_dir"],
        "model_cache",
        fold_splitter.file_attrs["dataset_name"],
    )
    split_name = fold_splitter.splits["split_name"]
    fname = f"{split_name} __ {featurizer.name} __ {model_label}.pkl"
    return os.path.join(model_dir, "objects", fname)

# VALIDATED 
def _save_ridge_fold(model, fold_model_path):
    os.makedirs(os.path.dirname(fold_model_path), exist_ok=True)
    print(f"Saving ridge model to {fold_model_path}")
    with open(fold_model_path, "wb") as fh:
        pickle.dump(model, fh)

# VALIDATED 
def _load_ridge_fold(fold_model_path):
    print(f"Loading ridge model from {fold_model_path}")
    with open(fold_model_path, "rb") as fh:
        return pickle.load(fh)

# VALIDATED - trains ridge ensemble with a list of folds
def train_ridge_ensemble_from_folds(protein_name, folds, training_config=None, ridge_config=None):
    training_config = deepcopy(training_config or {})
    ridge_config = deepcopy(ridge_config or {})
    use_cache = training_config.get("model_use_cache", True)

    featurizer = OneHotFeaturizer(
        protein=protein_name,
        use_cache=training_config.get("featurizer_use_cache", False),
    )

    fold_paths = [_ridge_fold_model_path(f, featurizer) for f in folds]

    if use_cache and all(os.path.exists(p) for p in fold_paths):
        models = []
        for fold_idx, (fold_splitter, path) in enumerate(zip(folds, fold_paths)):
            sk_model = _load_ridge_fold(path)
            fold_attrs = dict(fold_splitter.file_attrs)
            fold_attrs["model_name"] = f"Ridge_fold_{fold_idx}"
            models.append(_FoldRidgePredictor(sk_model, featurizer, file_attrs=fold_attrs))
        return {
            "models": models,
            "selected_reg_coef": None,
            "alpha_scores": None,
        }

    reg_coef_list = ridge_config.get("reg_coef_list", [0.1, 1.0, 10.0, 100.0])
    ridge_cv = RidgeCVRegressor(folds, featurizer, reg_coef_list=reg_coef_list)
    selected_reg_coef, alpha_scores = ridge_cv.run_cv()

    models = []
    for fold_idx, (fold_splitter, sk_model) in enumerate(
        zip(ridge_cv.fold_splitters, ridge_cv.get_best_fold_models())
    ):
        if use_cache:
            _save_ridge_fold(sk_model, fold_paths[fold_idx])
        fold_attrs = dict(fold_splitter.file_attrs)
        fold_attrs["model_name"] = f"Ridge_fold_{fold_idx}"
        models.append(_FoldRidgePredictor(sk_model, featurizer, file_attrs=fold_attrs))

    return {
        "models": models,
        "selected_reg_coef": selected_reg_coef,
        "alpha_scores": alpha_scores,
    }

# VALIDATED
def train_ridge_indicator_ensemble_from_folds(protein_name, folds, training_config=None, ridge_config=None):
    """Ridge ensemble using IndicatorFeaturizer fit per fold (basis depends on train split)."""
    training_config = deepcopy(training_config or {})
    ridge_config = deepcopy(ridge_config or {})
    use_cache = training_config.get("model_use_cache", True)

    fold_featurizers = [
        IndicatorFeaturizer(
            splitter=fold,
            protein=protein_name,
            use_cache=training_config.get("featurizer_use_cache", False),
        )
        for fold in folds
    ]

    fold_paths = [
        _ridge_fold_model_path(fold, featurizer)
        for fold, featurizer in zip(folds, fold_featurizers)
    ]

    if use_cache and all(os.path.exists(p) for p in fold_paths):
        models = []
        for fold_idx, (fold_splitter, featurizer, path) in enumerate(
            zip(folds, fold_featurizers, fold_paths)
        ):
            sk_model = _load_ridge_fold(path)
            fold_attrs = dict(fold_splitter.file_attrs)
            fold_attrs["model_name"] = f"Ridge_fold_{fold_idx}"
            models.append(_FoldRidgePredictor(sk_model, featurizer, file_attrs=fold_attrs))
        return {
            "models": models,
            "selected_reg_coef": None,
            "alpha_scores": None,
        }

    reg_coef_list = ridge_config.get("reg_coef_list", [0.1, 1.0, 10.0, 100.0])
    ridge_cv = RidgeCVRegressor(
        folds,
        fold_featurizers[0],
        reg_coef_list=reg_coef_list,
        fold_featurizers=fold_featurizers,
    )
    selected_reg_coef, alpha_scores = ridge_cv.run_cv()

    models = []
    for fold_idx, (fold_splitter, sk_model, featurizer) in enumerate(
        zip(ridge_cv.fold_splitters, ridge_cv.get_best_fold_models(), fold_featurizers)
    ):
        if use_cache:
            _save_ridge_fold(sk_model, fold_paths[fold_idx])
        fold_attrs = dict(fold_splitter.file_attrs)
        fold_attrs["model_name"] = f"Ridge_fold_{fold_idx}"
        models.append(_FoldRidgePredictor(sk_model, featurizer, file_attrs=fold_attrs))

    return {
        "models": models,
        "selected_reg_coef": selected_reg_coef,
        "alpha_scores": alpha_scores,
    }

# VALIDATED - trains fcn ensemble with a list of folds
def train_fcn_ensemble_from_folds(protein_name, folds, training_config=None, fcn_config=None):
    training_config = deepcopy(training_config or {})
    if fcn_config is None:
        raise ValueError("fcn_config is required for FCNN ensemble training.")

    featurizer = OneHotFeaturizer(
        protein=protein_name,
        use_cache=training_config.get("featurizer_use_cache", False),
    )

    models = []
    for fold in folds:
        model = Fcn(
            fold,
            featurizer,
            config=deepcopy(fcn_config),
            use_cache=training_config.get("model_use_cache", True),
            show_plots=False,
        )
        model.run_model(eval=False)
        models.append(model)

    return {
        "models": models,
    }

# VALIDATED
def train_fcn_indicator_ensemble_from_folds(protein_name, folds, training_config=None, fcn_config=None):
    """FCN ensemble using IndicatorFeaturizer fit per fold (basis depends on train split)."""
    training_config = deepcopy(training_config or {})
    if fcn_config is None:
        raise ValueError("fcn_config is required for FCNN ensemble training.")

    models = []
    for fold in folds:
        featurizer = IndicatorFeaturizer(
            splitter=fold,
            protein=protein_name,
            use_cache=training_config.get("featurizer_use_cache", False),
        )
        model = Fcn(
            fold,
            featurizer,
            config=deepcopy(fcn_config),
            use_cache=training_config.get("model_use_cache", True),
            show_plots=False,
        )
        model.run_model(eval=False)
        models.append(model)

    return {
        "models": models,
    }

# VALIDATED 
def _resolve_activity_column(dataframe):
    if 1 in dataframe.columns:
        return 1
    if "1" in dataframe.columns:
        return "1"
    raise ValueError(f"Could not find activity column 1/'1' in splitter.data columns: {list(dataframe.columns)}")

# VALIDATED 
def _resolve_sequence_column(dataframe):
    if 0 in dataframe.columns:
        return 0
    if "0" in dataframe.columns:
        return "0"
    raise ValueError(f"Could not find sequence column 0/'0' in splitter.data columns: {list(dataframe.columns)}")

# VALIDATED - builds test dataframe to save predictions
def build_mutload_test_df(splitter):
    data = splitter.data.copy()

    required_columns = {"group", "muts", "mut_load"}
    missing_columns = required_columns.difference(set(data.columns))
    if missing_columns:
        raise ValueError(
            "splitter.data is missing required columns for held-out predictions: "
            f"{sorted(list(missing_columns))}"
        )

    activity_col = _resolve_activity_column(data)
    sequence_col = _resolve_sequence_column(data)

    cols = ["muts", sequence_col, activity_col, "mut_load"]
    if "DMS_score_bin" in data.columns:
        cols.append("DMS_score_bin")

    test_df = data[data["group"] == 1][cols].copy()
    test_df = test_df.rename(
        columns={
            "muts": "mutant",
            sequence_col: "sequence",
            activity_col: "DMS_score",
        }
    )
    test_df["mutant"] = test_df["mutant"].astype(str)
    return test_df.reset_index(drop=True)

# VALIDATED - builds train+val dataframe to save predictions
def build_mutload_trainval_df(splitter):
    data = splitter.data.copy()

    required_columns = {"group", "muts", "mut_load"}
    missing_columns = required_columns.difference(set(data.columns))
    if missing_columns:
        raise ValueError(
            "splitter.data is missing required columns for train+val predictions: "
            f"{sorted(list(missing_columns))}"
        )

    activity_col = _resolve_activity_column(data)
    sequence_col = _resolve_sequence_column(data)

    cols = ["muts", sequence_col, activity_col, "mut_load"]
    if "DMS_score_bin" in data.columns:
        cols.append("DMS_score_bin")

    trainval_df = data[data["group"] != 1][cols].copy()
    trainval_df = trainval_df.rename(
        columns={
            "muts": "mutant",
            sequence_col: "sequence",
            activity_col: "DMS_score",
        }
    )
    trainval_df["mutant"] = trainval_df["mutant"].astype(str)
    trainval_df = trainval_df.drop_duplicates(subset="mutant")
    return trainval_df.reset_index(drop=True)


# VALIDATED - predicts sequences
def _predict_sequences(model, sequences, batch_size=50000):
    try:
        predictions = model.predict(sequences, batch_size=batch_size)
    except TypeError:
        predictions = model.predict(sequences)
    return np.asarray(predictions).reshape(-1)

# VALIDATED - builds test prediction dataframe
def build_test_prediction_df(test_df, models, model_name, batch_size=50000):
    prediction_df = test_df.copy()
    sequences = prediction_df["sequence"].to_numpy()

    pred_cols = []
    for split_idx, model in enumerate(models):
        pred_col = f"{model_name}_pred_split_{split_idx}"
        prediction_df[pred_col] = _predict_sequences(model, sequences, batch_size=batch_size)
        pred_cols.append(pred_col)

    prediction_df[f"{model_name}_pred_mean"] = prediction_df[pred_cols].mean(axis=1)
    return prediction_df

# VALIDATED
P8_MODEL_PREFIX_TO_CACHE_NAME = {
    "ridge": "RidgeCV",
    "fcn": "FCNN",
    "ridge_indicator": "RidgeCV",
}

# VALIDATED
P8_MODEL_PREFIX_TO_ENCODING = {
    "ridge": "onehot",
    "fcn": "onehot",
    "ridge_indicator": "indicator",
}

# VALIDATED
P8_TUNED_FCN_PREFIX_TO_CACHE_NAME = {
    "fcn_onehot": "FCNN",
}

# VALIDATED
P8_TUNED_FCN_PREFIX_TO_ENCODING = {
    "fcn_onehot": "onehot",
}

# VALIDATED
P8_TUNED_FCN_INDICATOR_PREFIX_TO_CACHE_NAME = {
    "fcn_indicator": "FCNN",
}

# VALIDATED
P8_TUNED_FCN_INDICATOR_PREFIX_TO_ENCODING = {
    "fcn_indicator": "indicator",
}

# VALIDATED
P8_FOLDS_PER_SUBSET = 5

# VALIDATED - coalesces control and matching replicate indices.
def coalesce_subset_replicate(control_replicate, matching_replicate):
    for value in (control_replicate, matching_replicate):
        if value is None:
            continue
        if isinstance(value, float) and pd.isna(value):
            continue
        if isinstance(value, str) and value == "":
            continue
        return int(float(value))
    return 0

# VALIDATED - builds cache keys for p8 datasets.
def build_p8_cache_keys(
    dataset_name,
    model,
    control_type,
    percentile_bin,
    bin_idx,
    control_replicate,
    replicate,
    encoding="onehot",
    train_max_mut_load=2,
    training_rounds=1,
):
    return {
        "method": "MULTI-evolve",
        "dataset_name": str(dataset_name),
        "encoding": str(encoding),
        "model": str(model),
        "dataset_type": str(control_type),
        "percentile_bin": str(percentile_bin),
        "bin_idx": int(bin_idx),
        "control_replicate": int(control_replicate),
        "replicate": int(replicate),
        "train_max_mut_load": int(train_max_mut_load),
        "training_rounds": int(training_rounds),
    }

# VALIDATED - gets singles from training doubles
def singles_from_training_doubles(subset_csv_path):
    df = pd.read_csv(subset_csv_path)
    df["mutant"] = df["mutant"].astype(str).str.replace(":", "/", regex=False)
    num_muts = df["mutant"].apply(lambda x: len(x.split("/")))
    doubles = df.loc[num_muts == 2, "mutant"]
    singles = set()
    for m in doubles:
        singles.update(m.split("/"))
    return singles


# VALIDATED - gets prediction for a specific fold and saves to cache
def prediction_split_to_cache_df(prediction_table, model_prefix, fold_idx):
    pred_col = f"{model_prefix}_pred_split_{fold_idx}"
    cache_df = prediction_table[["mutant", "DMS_score", "DMS_score_bin", pred_col]].copy()
    cache_df = cache_df.rename(columns={pred_col: "activity"})
    return cache_df.reset_index(drop=True)

# VALIDATED - gets double mutant and corresponding single mutant activities based on data
def build_double_mutant_activity_df(splitter):
    data = splitter.data.copy()

    if "muts" not in data.columns:
        raise ValueError(f"splitter.data must contain a 'muts' column. Found columns: {list(data.columns)}")
    if "mut_load" not in data.columns:
        raise ValueError(f"splitter.data must contain a 'mut_load' column. Found columns: {list(data.columns)}")

    activity_col = _resolve_activity_column(data)

    lookup_df = data[["muts", activity_col]].copy()
    lookup_df["muts"] = lookup_df["muts"].astype(str)
    lookup_df = lookup_df.drop_duplicates(subset="muts").set_index("muts")
    activity_lookup = lookup_df[activity_col].to_dict()

    double_df = data[data["mut_load"] == 2].copy()
    double_df["muts"] = double_df["muts"].astype(str)

    records = []
    for _, row in double_df.iterrows():
        double_mutant = row["muts"]
        single_mutants = double_mutant.split("/")
        if len(single_mutants) != 2:
            continue

        single_1, single_2 = single_mutants
        if single_1 not in activity_lookup or single_2 not in activity_lookup:
            continue

        records.append(
            {
                "double_mutant": double_mutant,
                "single_mutant_1": single_1,
                "single_mutant_2": single_2,
                "double_activity": row[activity_col],
                "single_activity_1": activity_lookup[single_1],
                "single_activity_2": activity_lookup[single_2],
            }
        )

    return pd.DataFrame(records)

# VALIDATED 
def build_prediction_df(splitter, models, model_name):
    data = splitter.data.copy()

    if 0 not in data.columns:
        raise ValueError(f"splitter.data must contain sequence column 0. Found columns: {list(data.columns)}")
    if "muts" not in data.columns:
        raise ValueError(f"splitter.data must contain a 'muts' column. Found columns: {list(data.columns)}")

    prediction_df = data[[0, "muts"]].copy()
    prediction_df = prediction_df.rename(columns={0: "sequence"})
    prediction_df["muts"] = prediction_df["muts"].astype(str)

    pred_cols = []
    for split_idx, model in enumerate(models):
        pred_col = f"{model_name}_pred_split_{split_idx}"
        prediction_df[pred_col] = model.predict(prediction_df["sequence"].to_numpy())
        pred_cols.append(pred_col)

    prediction_df[f"{model_name}_pred_mean"] = prediction_df[pred_cols].mean(axis=1)
    return prediction_df

# VALIDATED - maps predicted activities to double mutants
def map_predicted_activities_to_double_mutants(double_mutant_activity_df, prediction_df, model_name):
    pred_mean_col = f"{model_name}_pred_mean"
    if pred_mean_col not in prediction_df.columns:
        raise ValueError(
            f"prediction_df must contain '{pred_mean_col}'. Found columns: {list(prediction_df.columns)}"
        )

    mapped_df = double_mutant_activity_df.copy()
    pred_cols = [col for col in prediction_df.columns if col.startswith(f"{model_name}_pred_split_")]
    cols_to_map = ["muts", pred_mean_col] + pred_cols
    lookup_df = prediction_df[cols_to_map].drop_duplicates(subset="muts").set_index("muts")

    # label mean pred column
    mapped_df[f"{model_name}_double_pred"] = mapped_df["double_mutant"].map(lookup_df[pred_mean_col].to_dict())
    mapped_df[f"{model_name}_single_1_pred"] = mapped_df["single_mutant_1"].map(lookup_df[pred_mean_col].to_dict())
    mapped_df[f"{model_name}_single_2_pred"] = mapped_df["single_mutant_2"].map(lookup_df[pred_mean_col].to_dict())

    # label split pred columns
    for pred_col in pred_cols:
        split_suffix = pred_col.replace(f"{model_name}_pred_", "")
        mapped_df[f"{model_name}_double_{split_suffix}"] = mapped_df["double_mutant"].map(lookup_df[pred_col].to_dict())
        mapped_df[f"{model_name}_single_1_{split_suffix}"] = mapped_df["single_mutant_1"].map(lookup_df[pred_col].to_dict())
        mapped_df[f"{model_name}_single_2_{split_suffix}"] = mapped_df["single_mutant_2"].map(lookup_df[pred_col].to_dict())

    return mapped_df

# VALIDATED - adds model predictions to double mutant dataframe, iterating over a list of models
def add_model_predictions_to_double_mutant_df(double_mutant_df, prediction_dfs):
    result_df = double_mutant_df.copy()
    for model_name, prediction_df in prediction_dfs.items():
        result_df = map_predicted_activities_to_double_mutants(result_df, prediction_df, model_name)
    return result_df

# VALIDATED
def _maybe_transform_activity(values, log_transform, log_floor):
    series = pd.Series(values, dtype=float)
    if log_transform:
        if (series <= 0).any():
            raise ValueError("All activity values must be positive before log transform.")
        return np.log2(series.clip(lower=log_floor))
    return series

# VALIDATED - calculates epistasis residuals for a list of models, calculates epistasis mean and std over fold predictions
def add_epistasis_residuals(double_mutant_df, model_names, epistasis_config):
    result_df = double_mutant_df.copy()

    log_transform = epistasis_config.get("log_transform", True)
    log_floor = epistasis_config.get("log_floor", 1e-8)

    measured_double = _maybe_transform_activity(result_df["double_activity"], log_transform, log_floor)
    measured_single_1 = _maybe_transform_activity(result_df["single_activity_1"], log_transform, log_floor)
    measured_single_2 = _maybe_transform_activity(result_df["single_activity_2"], log_transform, log_floor)
    result_df["measured_epistasis"] = measured_double - (measured_single_1 + measured_single_2)

    for model_name in model_names:
        double_col = f"{model_name}_double_pred"
        single_1_col = f"{model_name}_single_1_pred"
        single_2_col = f"{model_name}_single_2_pred"

        missing_cols = [col for col in [double_col, single_1_col, single_2_col] if col not in result_df.columns]
        if missing_cols:
            raise ValueError(
                f"double_mutant_df is missing prediction columns for model '{model_name}': {missing_cols}"
            )

        pred_double = _maybe_transform_activity(result_df[double_col], log_transform, log_floor)
        pred_single_1 = _maybe_transform_activity(result_df[single_1_col], log_transform, log_floor)
        pred_single_2 = _maybe_transform_activity(result_df[single_2_col], log_transform, log_floor)
        result_df[f"{model_name}_epistasis"] = pred_double - (pred_single_1 + pred_single_2)

        split_epistasis_cols = []
        split_idx = 0
        while True:
            double_split_col = f"{model_name}_double_split_{split_idx}"
            single_1_split_col = f"{model_name}_single_1_split_{split_idx}"
            single_2_split_col = f"{model_name}_single_2_split_{split_idx}"
            if double_split_col not in result_df.columns:
                break

            pred_double_split = _maybe_transform_activity(result_df[double_split_col], log_transform, log_floor)
            pred_single_1_split = _maybe_transform_activity(result_df[single_1_split_col], log_transform, log_floor)
            pred_single_2_split = _maybe_transform_activity(result_df[single_2_split_col], log_transform, log_floor)

            epistasis_col = f"{model_name}_epistasis_split_{split_idx}"
            result_df[epistasis_col] = pred_double_split - (pred_single_1_split + pred_single_2_split)
            split_epistasis_cols.append(epistasis_col)
            split_idx += 1

        if split_epistasis_cols:
            result_df[f"{model_name}_epistasis_mean"] = result_df[split_epistasis_cols].mean(axis=1)
            result_df[f"{model_name}_epistasis_std"] = result_df[split_epistasis_cols].std(axis=1, ddof=1)

    return result_df

# VALIDATED - applies font defaults to a plot axis
def apply_axis_font_defaults(
    ax,
    title_size: int = DEFAULT_PLOT_TITLE_FONTSIZE,
    label_size: int = DEFAULT_PLOT_LABEL_FONTSIZE,
    tick_size: int = DEFAULT_PLOT_TICK_FONTSIZE,
):
    ax.title.set_fontsize(title_size)
    ax.xaxis.label.set_size(label_size)
    ax.yaxis.label.set_size(label_size)
    ax.tick_params(axis="both", labelsize=tick_size)


