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
    iter_ls = [0,1,2,3,4,5,6,7,8,9]

    cache_dir = 'p7_hyperparameter_tuning'

    # dataset directory
    main_dir = '../../../data/benchmark/'
    seq_dir = os.path.join(main_dir, 'sequences/')
    datasets_dir = os.path.join(main_dir, 'datasets/')
    low_n_dir = os.path.join(main_dir, 'low-n/')

    summary = pd.read_csv(os.path.join(main_dir, 'dataset_summary.csv'))

    #########################################################
    summary = summary.iloc[[dataset_index],:] # run one dataset per job
    #########################################################


    encoding = 'onehot'
    training_cache_dir = os.path.join(main_dir, f'training_cache/multievolve/{cache_dir}/', encoding)
    cache = TrainingCache(training_cache_dir)

    for index, row in summary.iterrows():

        # Dataset variables
        dataset_name, dataset_fname, sequence = receive_dataset_vars(row)
        wt_file = retrieve_wt_file(dataset_name, seq_dir, sequence)
        working_df_head, working_df_head_valid = preprocess_dataset(dataset_fname, datasets_dir, stringency='singles')
        total_num_doubles = (working_df_head_valid['num_mutations'] == 2).sum()

        # Iterate over low-n replicate datasets
        for iter in iter_ls:
            protein_name = os.path.join(f"benchmark/multievolve/{cache_dir}", dataset_name+"_lown_dataset_"+str(iter))
            train_df_path = os.path.join(low_n_dir, f'{dataset_name}_lown_dataset_{iter}.csv')

            # Feature representation
            feature = select_feature('onehot', protein_name)

            # Train on singles and doubles; hold out variants with >=3 mutations
            splitter = MutLoadProteinSplitter(protein_name, train_df_path, wt_file, csv_has_header=True,use_cache=True, y_scaling=True)
            splitter.split_data(max_train_muts=2, min_test_muts=3)

            # Predict only on the held-out high-mutational-load set
            test_set_df = splitter.data[splitter.data['group'] == 1][['muts',1, 'DMS_score_bin', 0]]
            test_set_df.columns = ['mutant','DMS_score','DMS_score_bin', 'sequences']
            seqs = test_set_df['sequences'].tolist()
            test_set_df.drop(columns=['sequences'], inplace=True)

            # get number of doubles in training set
            subset_num_doubles = (splitter.data['mut_load'] == 2).sum()
    
            # get training keys and check cache
            keys = {'method': 'MULTI-evolve',
                    'dataset_name': dataset_name,
                    'encoding': encoding,
                    'model': 'RidgeCV',
                    'replicate': iter, 
                    'train_max_mut_load': 2, 
                    'doubles_fraction': round(subset_num_doubles/total_num_doubles*100, 3),
                    'training_rounds': 1
                    }

            if cache.get(keys) is None:

                # Use a custom alpha grid for Ridge regularization
                reg_coef_list = [1e-1, 1e0, 1e1, 1e2, 1e3]
                model = RidgeRegressor(splitter, feature, use_cache=True, show_plots=True, reg_coef_list=reg_coef_list)
                stats = model.run_model(eval=False)

                preds = model.predict(seqs)

                # Cache held-out predictions for downstream analysis
                result_df = test_set_df.copy()
                result_df['activity'] = preds
                cache.set(keys, result_df)

            elif cache.get(keys) is not None:
                print('Already ran this training config.')
                continue # skip training
