# Arguments:
# fold: Fold number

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
        'fold',
        help='Fold number'   
    )

    return parser.parse_args()

if __name__ == "__main__":
    
    args = parse_args()

    fold = args.fold

    cache_dir = 'p2_hyperparameter_tuning'

    # dataset directory
    main_dir = '../../../data/benchmark/'
    seq_dir = os.path.join(main_dir, 'sequences/')
    datasets_dir = os.path.join(main_dir, 'datasets/')

    summary = pd.read_csv(os.path.join(main_dir, 'dataset_summary.csv'))

    #########################################################
    # summary = summary.iloc[[0],:] # bottleneck for testing (optional)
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
        feature = select_feature('onehot', protein_name)
        featurizers = [feature]     
        
        # get splitters 
        # Generate mutational-load CV splits and select the requested fold.
        splitter = MutLoadProteinSplitter(protein_name, train_df, wt_file, use_cache=True, y_scaling=True, val_split=0.15)
        splitter.split_data(max_train_muts=2, min_test_muts=4, k_folds=5)
        splitters = [splitter.folds[int(fold)]]
        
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
