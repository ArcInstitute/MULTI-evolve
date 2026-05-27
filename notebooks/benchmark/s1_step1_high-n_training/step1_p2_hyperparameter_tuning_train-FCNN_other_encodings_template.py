# This script trains a specific dataset across multiple features and was run across all proteins across multiple Google Cloud VMs.
# Arguments:
# dataset_index: Dataset index

from pathlib import Path
import argparse
import sys

from multievolve.splitters import *
from multievolve.featurizers import *
from multievolve.predictors import *
from multievolve.proposers import *
from multievolve.utils import *

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train multievolveneural network models')

    parser.add_argument(
        'dataset_index',
        help='Dataset index' ,  
    )

    return parser.parse_args()

if __name__ == "__main__":
    
    args = parse_args()

    dataset_index = args.dataset_index

    cache_dir = 'p2_hyperparameter_tuning'

    # dataset directory
    main_dir = '../../../data/benchmark/'
    seq_dir = os.path.join(main_dir, 'sequences/')
    datasets_dir = os.path.join(main_dir, 'datasets/')

    summary = pd.read_csv(os.path.join(main_dir, 'dataset_summary.csv'))

    #########################################################
    summary = summary.iloc[[int(dataset_index)],:] # Select the dataset assigned by the command-line dataset_index.
    #########################################################

    for index, row in summary.iterrows():

        # default variables
        dataset_name, dataset_fname, sequence = receive_dataset_vars(row) # get dataset vars
        wt_file = retrieve_wt_file(dataset_name, seq_dir, sequence) # generate fasta file of sequence
        # Load dataset and retain variants whose component single mutants are observed.
        working_df_head, working_df_head_valid = preprocess_dataset(dataset_fname, datasets_dir, stringency='singles') # get dataset

        # variables for training models
        protein_name = os.path.join(f"benchmark/multievolve/{cache_dir}", dataset_name)
        train_df = working_df_head_valid[['mutant','DMS_score','DMS_score_bin']].copy()
        
        # get feature
        aaidx = select_feature('aaidx', protein_name)
        georgiev = select_feature('georgiev', protein_name)
        ankh = select_feature('ankh_large', protein_name)
        esm2_15b = select_feature('esm2_15b', protein_name)
        esm2_3b = select_feature('esm2_3b', protein_name)
        featurizers = [ankh, aaidx, georgiev, esm2_15b, esm2_3b]     
        
        # get splitters 
        # Generate mutational-load CV splits for each training load.
        splitters = []
        for max_train_mut_load in range(1,4,1):
            splitter = MutLoadProteinSplitter(protein_name, train_df, wt_file, use_cache=True, y_scaling=True, val_split=0.15)
            splitter.split_data(max_train_muts=max_train_mut_load, min_test_muts=4, k_folds=5)
            splitters = splitters + splitter.folds
        
        models = [Fcn]

        run_nn_model_experiments(splitters, 
                                featurizers, 
                                models, 
                                experiment_name=dataset_name+f'_{cache_dir}_v3',
                                use_cache=True,
                                sweep_depth='custom', 
                                search_method='grid',
                                count=1
                                )
