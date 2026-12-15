# %%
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

cache_dir = 'p7_hyperparameter_tuning'

# %%
# dataset directory
cache_dir = 'p7_hyperparameter_tuning'
main_dir = '../../../data/benchmark/'
seq_dir = os.path.join(main_dir, 'sequences/')
datasets_dir = os.path.join(main_dir, 'datasets/')
low_n_dir = os.path.join(main_dir, 'low-n/')

training_cache_dir_main = f'training_cache/multievolve/{cache_dir}/'
training_configs = pd.read_csv(os.path.join(main_dir, training_cache_dir_main, 'train_configs.csv'))

# %%
summary = pd.read_csv(os.path.join(main_dir, 'dataset_summary.csv'))

# summary = summary.iloc[0:1,:]

# %%
pred_batch_size = 50000

for encoding, encoding_label in encodings.items():
    training_cache_dir = os.path.join(main_dir, f'training_cache/multievolve/{cache_dir}/', encoding)
    cache = TrainingCache(training_cache_dir)

    for index, row in summary.iterrows():

            # default variables
            dataset_name, dataset_fname, sequence = receive_dataset_vars(row) # get dataset vars
            wt_file = retrieve_wt_file(dataset_name, seq_dir, sequence) # generate fasta file of sequence
            working_df_head, working_df_head_valid = preprocess_dataset(dataset_fname, datasets_dir, stringency='singles') # get dataset
            total_num_doubles = (working_df_head_valid['num_mutations'] == 2).sum() # get number of doubles to calculate fraction trained on later

            # get training configs
            condition = (training_configs['DMS_id'] == dataset_name)
            training_configs_dataset = training_configs[condition]
            batch_size = int(training_configs_dataset['batch_size'].values[0])
            learning_rate = float(training_configs_dataset['learning_rate'].values[0])
            num_layers = int(training_configs_dataset['num_layers'].values[0])

            for iter in range(10):
                protein_name = os.path.join(f"benchmark/multievolve/{cache_dir}", dataset_name+"_lown_dataset_"+str(iter))
                train_df_path = os.path.join(low_n_dir, f'{dataset_name}_lown_dataset_{iter}.csv')

                # get feature
                feature = select_feature('onehot', protein_name)

                # get splitters 
                # Generate one mutational-load split for this low-n replicate.
                splitter = MutLoadProteinSplitter(protein_name, train_df_path, wt_file, csv_has_header=True,use_cache=True, y_scaling=True, val_split=0.15)
                splitter.split_data(max_train_muts=2, min_test_muts=3)

                # get test set
                test_set_df = splitter.data[splitter.data['group'] == 1][['muts',1, 'DMS_score_bin', 0]]
                test_set_df.columns = ['mutant','DMS_score','DMS_score_bin', 'sequences']
                seqs = test_set_df['sequences'].tolist()
                test_set_df.drop(columns=['sequences'], inplace=True)

                # Count double mutants in the low-n train/validation pool for cache metadata
                subset_num_doubles = (splitter.data['mut_load'] == 2).sum()

                # get neural network model config
                config = {
                        'layer_size': 100,
                        'num_layers' : num_layers,
                        'learning_rate': learning_rate,
                        'batch_size': batch_size,
                        'optimizer': 'adam',
                        'epochs': 300
                        }
        
                # get training keys and check cache

                keys = {'method': 'MULTI-evolve',
                        'dataset_name': dataset_name,
                        'encoding': encoding,
                        'model': 'fcn',
                        'replicate': iter, 
                        'train_max_mut_load': 2, 
                        'doubles_fraction': round(subset_num_doubles/total_num_doubles*100, 3),
                        'training_rounds': 1
                        }

                if cache.get(keys) is None:

                    # Train/load model, then predict held-out variants with mutational load >= 3.
                    model = Fcn(splitter, feature, config=config, use_cache=True)
                    stat = model.run_model(eval=False)

                    preds = model.predict(seqs, batch_size=pred_batch_size)

                    # output results
                    result_df = test_set_df.copy()
                    result_df['activity'] = preds
                    cache.set(keys, result_df)

                elif cache.get(keys) is not None:
                    print('Already ran this training config.')
                    continue # skip training


