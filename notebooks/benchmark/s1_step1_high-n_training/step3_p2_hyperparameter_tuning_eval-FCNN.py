# This script only evaluates the one-hot encoding based models trained during the hyperparameter tuning step.
# Depending on what encodings were trained, you will need to uncomment the other encodings to evaluate them.

from pathlib import Path
import sys

from multievolve.splitters import *
from multievolve.featurizers import *
from multievolve.predictors import *
from multievolve.proposers import *
from multievolve.utils import *

# %%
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

# %%
# dataset directory
main_dir = '../../../data/benchmark/'
seq_dir = os.path.join(main_dir, 'sequences/')
datasets_dir = os.path.join(main_dir, 'datasets/')

training_configs = pd.read_csv(os.path.join(main_dir, f'training_cache/multievolve/{cache_dir}/', 'train_configs.csv'), index_col=0)

# %%
summary = pd.read_csv(os.path.join(main_dir, 'dataset_summary.csv'))


# %%
pred_batch_size = 50000

for encoding, encoding_label in encodings.items():
    training_cache_dir = os.path.join(main_dir, f'training_cache/multievolve/{cache_dir}/', encoding)
    cache = TrainingCache(training_cache_dir)

    for index, row in summary.iterrows():

            # default variables
            dataset_name, dataset_fname, sequence = receive_dataset_vars(row) # get dataset vars
            wt_file = retrieve_wt_file(dataset_name, seq_dir, sequence) # generate fasta file of sequence
            # Load dataset and retain variants whose component single mutants are observed.
            working_df_head, working_df_head_valid = preprocess_dataset(dataset_fname, datasets_dir, stringency='singles') # get dataset

            # list of sequences
            seqs = working_df_head_valid['mutated_sequence'].tolist()

            # variables for training models
            protein_name = os.path.join(f"benchmark/multievolve/{cache_dir}", dataset_name)
            train_df = working_df_head_valid[['mutant','DMS_score','DMS_score_bin']].copy()
            
            # get feature
            feature = select_feature(encoding, protein_name)

            # get splitters
            splitters = []
            folds = 5

            batch_sizes = []
            learning_rates = []
            num_layers = []

            # iterate over different mutational loads for training input
            for max_train_mut_load in range(1,4,1):

                    # get training configs
                    condition = (training_configs['DMS_id'] == dataset_name) & (training_configs['Training Load'] == max_train_mut_load) & (training_configs['Feature'] == encoding_label)
                    training_configs_dataset = training_configs[condition]                    
                    batch_sizes = batch_sizes + [int(training_configs_dataset['batch_size'].values[0])]*folds
                    learning_rates = learning_rates + [float(training_configs_dataset['learning_rate'].values[0])]*folds
                    num_layers = num_layers + [int(training_configs_dataset['num_layers'].values[0])]*folds
                
                    # Recreate mutational-load CV splitters for this training load.
                    splitter = MutLoadProteinSplitter(protein_name, train_df, wt_file, use_cache=True, y_scaling=True, val_split=0.15)

                    # check max mut_load in data and skip if max_mut_load is less than max_train_mut_load
                    max_mut_load = splitter.data['mut_load'].max()
                    if max_mut_load <= max_train_mut_load:
                            print(f'{dataset_name} has a max of {max_mut_load} mutational load')
                            continue

                    # split data
                    splitter.split_data(max_train_muts=max_train_mut_load, min_test_muts=4, k_folds=folds)

                    # add splitters to list
                    splitters = splitters + splitter.folds

            #########################################################
            # splitters = splitters[:1] # bottleneck for testing (optional)
            #########################################################

            # run training configs
            for splitter_index, splitter in enumerate(splitters):

                # get training keys and check cache

                keys = {'method': 'MULTI-evolve',
                        'dataset_name': dataset_name,
                        'encoding': encoding,
                        'model': 'fcn',
                        'replicate': splitter_index % 5 + 1, 
                        'train_max_mut_load': splitter_index // 5 + 1, 
                        # This labels the full-doubles training comparison condition,
                        # making it easier to identify which runs should be compared.
                        'doubles_fraction': 100,
                        'training_rounds': 1
                        }

                if cache.get(keys) is None:
                    
                    # get neural network model config
                    config = {
                            'layer_size': 100,
                            'num_layers' : num_layers[splitter_index],
                            'learning_rate': learning_rates[splitter_index],
                            'batch_size': batch_sizes[splitter_index],
                            'optimizer': 'adam',
                            'epochs': 300
                        }

                    # Train/load model, then predict all retained variants for downstream filtering.
                    model = Fcn(splitter, feature, config=config, use_cache=True)
                    stat = model.run_model(eval=False)

                    preds = []
                    for i in range(0, len(seqs),pred_batch_size):
                        batch_seqs = seqs[i:i + pred_batch_size]
                        batch_preds = model.predict(batch_seqs, batch_size=pred_batch_size)
                        preds = preds + batch_preds.tolist()

                    # output results
                    result_df = train_df.copy()
                    result_df['activity'] = preds
                    cache.set(keys, result_df)

                elif cache.get(keys) is not None:
                    print(dataset_name, encoding, splitter_index)
                    print('Already ran this training config.')
                    continue # skip training
