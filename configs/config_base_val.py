import os
import torch
import DA.data_augmentation_albumentations as data_augmentation_albumentations
import net_models_torch
import state_manager_torch
import mutations
import chromosomes
import train_with_DA
import evolution_mod_functions
import sl_evaluation_medmnist_val as sl_evaluation_medmnist

ROTNET_DA = [[0, [1.0, 0.2, 0.2, 0.2, 0.2]], [1, [0.5, 0.5, 0.5, 0.5, 0.5]]]

from medmnist import INFO

DATA_FLAG = os.getenv('DATA_FLAG', 'breastmnist').lower()
RESNET_FLAG = os.getenv('RESNET_FLAG', 'resnet18').lower()
if DATA_FLAG not in INFO or INFO[DATA_FLAG]['task'] not in ('binary-class', 'multi-class') or DATA_FLAG.endswith('3d'):
    raise ValueError('Choose a 2D binary or multi-class MedMNIST dataset')
if RESNET_FLAG not in ('resnet18', 'resnet50'):
    raise ValueError('RESNET_FLAG must be resnet18 or resnet50')
NUM_CLASSES_MEDMNIST = len(INFO[DATA_FLAG]['label'])
if int(os.getenv('NUM_CLASSES_MEDMNIST', NUM_CLASSES_MEDMNIST)) != NUM_CLASSES_MEDMNIST:
    raise ValueError('NUM_CLASSES_MEDMNIST does not match the dataset')
if os.getenv('RANDOM_SEARCH', 'false').lower() not in ('true', 'false'):
    raise ValueError('RANDOM_SEARCH must be true or false')

RESULTS_BASE_DIR = os.getenv('RESULTS_BASE_DIR', '.')

config = {}

config['random_search'] = os.getenv('RANDOM_SEARCH', 'False').lower() == 'true'
config['debug'] = False

if RESNET_FLAG == 'resnet18':
    config['model'] = net_models_torch.TrainResNet18Simple
else:
    config['model'] = net_models_torch.TrainResNet50Simple

import dataset.data_processing_medmnist_val as data_processing_medmnist

# experiment configs
if config['random_search'] == True:
    config['base_experiment_name'] = f"VAL_optimize_do_{DATA_FLAG}_{RESNET_FLAG}_RandomSearch"
else:
    config['base_experiment_name'] = f"VAL_optimize_do_{DATA_FLAG}_{RESNET_FLAG}"

config['experiment_name'] = config['base_experiment_name']
config['output_csv_folder'] = os.path.join(RESULTS_BASE_DIR, "VAL_output_csv_" + config['base_experiment_name'])
config['seeds'] = range(1, 11)
config['seed'] = config['seeds'][0]
config['state_folder'] = os.path.join(RESULTS_BASE_DIR, "VAL_states")
config['state_file'] = None
config['load_state'] = state_manager_torch.load_state
config['save_state'] = state_manager_torch.save_state
config['every_gen_state_reset'] = None

# dataset configs
config['dataset'] = DATA_FLAG
config['dim'] = (28, 28, 1)
config['num_classes'] = NUM_CLASSES_MEDMNIST
config['num_classes_downstream'] = config['num_classes']
config['num_classes_pretext'] = 4
config['cache_folder'] = os.path.join(RESULTS_BASE_DIR, f"cache_{DATA_FLAG}_torch")
config['delete_cache'] = False

# data loading functions
config['load_dataset_func'] = data_processing_medmnist.load_dataset_simple
config['data_loader_func'] = data_processing_medmnist.create_data_loaders_simple
config['dataset_transforms'] = data_processing_medmnist.dataset_transforms


# augmentation configs
config['individual_evaluation_func'] = train_with_DA.train_and_evaluate_individual
config['augment_dataset'] = True
config['min_da_prob'] = 0.1
config['max_da_prob'] = 0.9
config['da_funcs'] = data_augmentation_albumentations.da_funcs_probs(config['min_da_prob'], config['max_da_prob'], config['dim'][:2])
config['device'] = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device {config['device']}")
# config['shuffle_dataset'] = False     # shuffle with sampler
config['evolution_type'] = "simultaneous"   # "same"/"simultaneous"
config['fix_pretext_da'] = []                                    # ROTNET_DA --------------------- DA
config['fix_downstream_da'] = None      # ROTNET_DA
# config['base_pretrained_pretext_model'] = os.path.join("models", "rn_pretext_0.pt")
# config['pretrained_pretext_model'] = config['base_pretrained_pretext_model']
# config['extended_pretrained_pretext_model'] = os.path.join("models", "rn_100_pretext_6.pt")
config['base_pretrained_pretext_model'] = None
config['pretrained_pretext_model'] = None
config['extended_pretrained_pretext_model'] = None

# model training configs
config['framework'] = 'torch'
config['finetune_backbone'] = False
config['base_epochs'] = 100
config['epochs'] = config['base_epochs']
config['extended_epochs'] = 0
config['base_pretext_epochs'] = lambda: config['epochs']
config['base_downstream_epochs'] = lambda: config['epochs']
config['pretext_epochs'] = config['base_pretext_epochs']
config['downstream_epochs'] = config['base_downstream_epochs']
config['extended_pretext_epochs'] = lambda: config['extended_epochs']
config['extended_downstream_epochs'] = lambda: config['extended_epochs']
config['batch_size'] = 128
config['pretext_batch_size'] = lambda: config['batch_size'] * 4
config['downstream_batch_size'] = lambda: config['batch_size']
config['num_workers'] = 4
config['model_evaluate_func'] = sl_evaluation_medmnist.evaluate_sl
config['check_memory_leaks'] = False
config['track_train_bottleneck'] = False
config['save_models_folder'] = None
config['save_pretext_model'] = None
config['save_downstream_model'] = None
# config['save_models_folder'] = "models"
# config['save_pretext_model'] = config['base_experiment_name'] + "_pretext"
# config['save_downstream_model'] = config['base_experiment_name'] + "_downstream"
config['shuffle_dataset'] = True
#config['confusion_matrix_config'] = None
config['rotations_on_cuda'] = False
config['confusion_matrix_config'] = {
     'print_confusion_matrix': True,
     'confusion_matrix_folder': os.path.join(RESULTS_BASE_DIR, "output_confusion_matrix"),
     'confusion_matrix_pretext_file': "confusion_matrix_pretext.txt",
     'confusion_matrix_downstream_file': "confusion_matrix_downstream.txt",
     'num_classes_pretext': config['num_classes_pretext'],
     'num_classes_downstream': config['num_classes_downstream']
}
# config['torch_float_type'] = torch.float16

# evolutionary algorithm configs
config['n_pr'] = 4
config['start_parent'] = None
config['start_population'] = None
config['best_n'] = 5
config['best_individuals'] = None
config['extended_isolated_run'] = False
config['current_run_generations'] = 0
config['max_generations_per_run'] = None
config['start_gen'] = 1
config['stop_gen'] = 200
config['population_size'] = 5
config['max_chromosomes'] = 5
config['recalculate_best'] = True
config['create_da_func'] = chromosomes.random_da_func(len(config['da_funcs']))
config['create_pr'] = chromosomes.random_pr
config['create_chromosome'] = chromosomes.create_chromosome_2_levels(config['create_da_func'], config['create_pr'], config['n_pr'])
config['da_func_mutation'] = chromosomes.random_da_func(len(config['da_funcs']))
config['pr_mutation'] = chromosomes.random_pr_gaussian(0.1)
config['mutation'] = mutations.mutate_remove_change_add_seq(0.66, 0.33, 0.66)
config['evolution_mods'] = {
    201: evolution_mod_functions.extended_gens
}
