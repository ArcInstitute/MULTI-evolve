import shutil
import tempfile
import unittest
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from multievolve.featurizers import IndicatorFeaturizer
from multievolve.predictors import RidgeRegressor
from multievolve.splitters import RandomProteinSplitter
from multievolve.utils.data_utils import MutationFormat


WT_SEQ = "ACDEFG"
DATA_ROWS = [
    ("WT", 0.0),
    ("A1V", 1.0),
    ("C2Y", 2.0),
    ("D3H", 3.0),
    ("A1V/C2Y", 4.0),
    ("A1V/D3H", 5.0),
    ("A1V/C2Y/D3H", 6.0),
    ("E4L/F5M/G6N", 7.0),
]


def to_full_sequence(mutation_string):
    return MutationFormat(mutation_string, WT_SEQ).to_full_sequence()


class IndicatorFeaturizerTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmpdir.name)
        self.protein_names = []

    def tearDown(self):
        for protein_name in self.protein_names:
            protein_dir = Path(__file__).resolve().parents[1] / "proteins" / protein_name
            shutil.rmtree(protein_dir, ignore_errors=True)
        self.tmpdir.cleanup()

    def build_splitter(self, rows=DATA_ROWS, use_cache=False, protein_name=None):
        protein_name = protein_name or f"indicator-{uuid.uuid4().hex[:8]}"
        if protein_name not in self.protein_names:
            self.protein_names.append(protein_name)

        wt_file = self.tmp_path / f"{protein_name}.fasta"
        wt_file.write_text(f">{protein_name}\n{WT_SEQ}\n")

        data = pd.DataFrame(rows, columns=["mutant", "score"])
        splitter = RandomProteinSplitter(
            protein_name=protein_name,
            data=data,
            wt_file=str(wt_file),
            use_cache=use_cache,
            y_scaling=False,
            val_split=None,
            random_state=0,
        )
        return splitter, protein_name

    def test_indicator_basis_comes_from_low_order_mutants(self):
        splitter, protein_name = self.build_splitter()
        featurizer = IndicatorFeaturizer(splitter=splitter, protein=protein_name)

        self.assertEqual(featurizer.single_features, ["A1V", "C2Y", "D3H"])
        self.assertEqual(featurizer.pair_features, ["A1V|C2Y", "A1V|D3H"])
        self.assertEqual(
            featurizer.feature_names,
            ["A1V", "C2Y", "D3H", "A1V|C2Y", "A1V|D3H"],
        )

    def test_indicator_featurizes_wt_single_double_and_higher_order_sequences(self):
        splitter, protein_name = self.build_splitter()
        featurizer = IndicatorFeaturizer(splitter=splitter, protein=protein_name)

        seqs = [
            WT_SEQ,
            to_full_sequence("A1V"),
            to_full_sequence("A1V/C2Y"),
            to_full_sequence("A1V/C2Y/D3H"),
            to_full_sequence("C2Y/D3H"),
            to_full_sequence("E4L"),
        ]

        X = featurizer.featurize(seqs)
        expected = np.array(
            [
                [0, 0, 0, 0, 0],
                [1, 0, 0, 0, 0],
                [1, 1, 0, 1, 0],
                [1, 1, 1, 1, 1],
                [0, 1, 1, 0, 0],
                [0, 0, 0, 0, 0],
            ],
            dtype=np.float32,
        )

        np.testing.assert_array_equal(X, expected)

    def test_indicator_cache_namespace_depends_on_basis(self):
        rows_alt = DATA_ROWS + [("C2Y/D3H", 8.0)]
        protein_name = f"indicator-cache-{uuid.uuid4().hex[:8]}"
        splitter_a, protein_name = self.build_splitter(
            use_cache=False,
            protein_name=protein_name,
        )
        splitter_b, _ = self.build_splitter(
            rows=rows_alt,
            use_cache=False,
            protein_name=protein_name,
        )

        featurizer_a = IndicatorFeaturizer(
            splitter=splitter_a,
            protein=protein_name,
            use_cache=True,
        )
        featurizer_b = IndicatorFeaturizer(
            splitter=splitter_b,
            protein=protein_name,
            use_cache=True,
        )

        self.assertNotEqual(featurizer_a.model_type, featurizer_b.model_type)

        featurizer_a.featurize([to_full_sequence("A1V/C2Y")])
        featurizer_b.featurize([to_full_sequence("C2Y/D3H")])

        feature_cache_dir = (
            Path(__file__).resolve().parents[1]
            / "proteins"
            / protein_name
            / "feature_cache"
        )
        self.assertTrue((feature_cache_dir / featurizer_a.model_type).exists())
        self.assertTrue((feature_cache_dir / featurizer_b.model_type).exists())

    def test_indicator_works_with_existing_regression_flow(self):
        splitter, protein_name = self.build_splitter()
        splitter.split_data(test_size=0.25)

        featurizer = IndicatorFeaturizer(splitter=splitter, protein=protein_name)
        regressor = RidgeRegressor(
            splitter,
            featurizer,
            reg_coef=0.1,
            use_cache=False,
            show_plots=False,
        )
        stats = regressor.run_model()

        X_train = featurizer.featurize(splitter.splits["X_train"])
        X_test = featurizer.featurize(splitter.splits["X_test"])

        self.assertEqual(X_train.shape[1], len(featurizer.feature_names))
        self.assertEqual(X_test.shape[1], len(featurizer.feature_names))
        self.assertIn("Pearson r", stats)
        self.assertIn("Spearman r", stats)


if __name__ == "__main__":
    unittest.main()
