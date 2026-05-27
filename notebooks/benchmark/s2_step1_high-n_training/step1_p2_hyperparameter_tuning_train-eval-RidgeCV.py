# %%
from pathlib import Path
import argparse
import sys

from multievolve.splitters import *
from multievolve.featurizers import *
from multievolve.predictors import *
from multievolve.proposers import *
from multievolve.utils import *


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset_index', type=int, help='Dataset index')
    return parser.parse_args()


if __name__ == "__main__":

    args = parse_args()
    dataset_index = args.dataset_index

    encodings = {
        'onehot': 'onehot',
        # 'esm2_15b': 'esm_embed_2_15b',
        # 'esm2_3b': 'esm_embed_2_3b',
        # 'georgiev': 'georgiev',
        # 'aaidx': 'aa_idx',
        # 'ankh_large': 'ankh_large',
        # 'ProtT5_XL_U50_Embed': 'ProtT5_XL_U50_Embed'
    }

    cache_dir = 'p2_hyperparameter_tuning'

    # dataset directory
    main_dir = '../../../data/benchmark/'
    seq_dir = os.path.join(main_dir, 'sequences/')
    datasets_dir = os.path.join(main_dir, 'datasets/')

    summary = pd.read_csv(os.path.join(main_dir, 'dataset_summary.csv'))

    #########################################################
    summary = summary.iloc[[dataset_index],:] # run one dataset per job
    #########################################################

    pred_batch_size = 50000

    for encoding, encoding_label in encodings.items():
        training_cache_dir = os.path.join(main_dir, f'training_cache/multievolve/{cache_dir}/', encoding)
        cache = TrainingCache(training_cache_dir)

        for index, row in summary.iterrows():

                # Dataset variables
                dataset_name, dataset_fname, sequence = receive_dataset_vars(row)
                wt_file = retrieve_wt_file(dataset_name, seq_dir, sequence)
                # Keep variants whose component single mutants are present in the dataset
                working_df_head, working_df_head_valid = preprocess_dataset(dataset_fname, datasets_dir, stringency='singles')

                # Predict on all valid variants; downstream analysis filters by test mutational load
                seqs = working_df_head_valid['mutated_sequence'].tolist()

                # Variables for training models
                protein_name = os.path.join(f"benchmark/multievolve/{cache_dir}", dataset_name)
                train_df = working_df_head_valid[['mutant','DMS_score','DMS_score_bin']].copy()

                # Feature representation
                feature = select_feature(encoding, protein_name)

                # Generate five validation folds for each training mutational-load limit
                splitters = []
                folds = 5

                # Iterate over different mutational-load limits for training input
                for max_train_mut_load in range(1,4,1):

                    # Split by mutational load, then withhold one fold from the training region
                    splitter = MutLoadProteinSplitter(protein_name, train_df, wt_file, use_cache=True, y_scaling=True, val_split=0.15)

                    # Skip if the dataset does not extend beyond the requested training load
                    max_mut_load = splitter.data['mut_load'].max()
                    if max_mut_load <= max_train_mut_load:
                            print(f'{dataset_name} has a max of {max_mut_load} mutational load')
                            continue

                    # Train on variants up to max_train_mut_load; hold out variants with >=4 mutations
                    splitter.split_data(max_train_muts=max_train_mut_load, min_test_muts=4, k_folds=folds)

                    # Add fold-specific splitters to the training run list
                    splitters = splitters + splitter.folds

                # Select alpha jointly across the 5 folds within each mut_load group, reusing the cached
                # per-fold models for prediction (no retraining)
                reg_coef_list = [1e-1, 1e0, 1e1, 1e2, 1e3]
                for mut_load_offset in range(0, len(splitters), folds):
                    fold_group = splitters[mut_load_offset:mut_load_offset + folds]

                    fold_keys = []
                    for fold_idx in range(len(fold_group)):
                        splitter_index = mut_load_offset + fold_idx
                        fold_keys.append({
                            'method': 'MULTI-evolve',
                            'dataset_name': dataset_name,
                            'encoding': encoding,
                            'model': 'RidgeCV',
                            'replicate': splitter_index % 5 + 1,
                            'train_max_mut_load': splitter_index // 5 + 1,
                            'doubles_fraction': 100,
                            'training_rounds': 1,
                        })

                    if all(cache.get(k) is not None for k in fold_keys):
                        print(dataset_name, encoding, f'mut_load_group offset={mut_load_offset}')
                        print('Already ran this training config.')
                        continue

                    ridge_cv = RidgeCVRegressor(fold_group, feature, reg_coef_list=reg_coef_list)
                    ridge_cv.select_alpha()
                    print(f'Selected alpha={ridge_cv.best_reg_coef} for {dataset_name} mut_load group offset={mut_load_offset}')

                    for fold_idx in range(len(fold_group)):
                        keys = fold_keys[fold_idx]
                        if cache.get(keys) is not None:
                            continue

                        preds = []
                        for i in range(0, len(seqs), pred_batch_size):
                            batch_preds = ridge_cv.predict_with_fold_model(fold_idx, seqs[i:i + pred_batch_size])
                            preds = preds + batch_preds.tolist()

                        result_df = train_df.copy()
                        result_df['activity'] = preds
                        cache.set(keys, result_df)
