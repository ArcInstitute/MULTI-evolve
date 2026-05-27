# Arguments:
# dataset_index: Dataset index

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
    # parser.add_argument('low_n_index', type=int, help='Low-n index')
    return parser.parse_args()

if __name__ == "__main__":

    args = parse_args()
    dataset_index = args.dataset_index
    # low_n_index = args.low_n_index
    iter_ls = [0,1,2,3,4,5,6,7,8,9]
    # iter_ls = [iter_ls[low_n_index]]

    cache_dir = 'p7_hyperparameter_tuning'

    # dataset directory
    main_dir = '../../../data/benchmark/'
    seq_dir = os.path.join(main_dir, 'sequences/')
    low_n_dir = os.path.join(main_dir, 'low-n/')

    summary = pd.read_csv(os.path.join(main_dir, 'dataset_summary.csv'))

    #########################################################
    summary = summary.iloc[[dataset_index],:] # Select the dataset assigned by the command-line dataset_index.
    #########################################################

    for index, row in summary.iterrows():

        # default variables
        dataset_name, dataset_fname, sequence = receive_dataset_vars(row) # get dataset vars
        wt_file = retrieve_wt_file(dataset_name, seq_dir, sequence) # generate fasta file of sequence

        # choose low-n dataset
        for iter in iter_ls:
            protein_name = os.path.join(f"benchmark/multievolve/{cache_dir}", dataset_name+"_lown_dataset_"+str(iter))
            train_df_path = os.path.join(low_n_dir, f'{dataset_name}_lown_dataset_{iter}.csv')
            
            # get feature
            onehot = select_feature('onehot', protein_name)
            featurizers = [onehot]
            
            # get splitters 
            # generate split based on mutational load
            splitter = MutLoadProteinSplitter(protein_name, train_df_path, wt_file, csv_has_header=True,use_cache=True, y_scaling=True, val_split=0.15)
            splitter.split_data(max_train_muts=2, min_test_muts=3)
            splitters = [splitter]
            
            # choose models
            models = [Fcn]

            # run training
            run_nn_model_experiments(splitters, 
                                    featurizers, 
                                    models, 
                                    experiment_name=dataset_name+f'_{cache_dir}_v2',
                                    use_cache=True,
                                    sweep_depth='custom', 
                                    search_method='grid',
                                    count=1
                                    )


