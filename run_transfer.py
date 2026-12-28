"""Transfer a fixed policy to bicubically resized MedMNIST images."""
import argparse
import ast
import csv
import math
import os
from pathlib import Path
import random
import time

DATASETS = ('breastmnist', 'dermamnist', 'pneumoniamnist', 'organcmnist')
MODELS = ('resnet18', 'resnet50')


def select_policy(root, dataset, model, source_seed=None):
    """Use the first maximum within a file. Prefer the lowest seed on ties."""
    name = f'VAL_optimize_do_{dataset}_{model}'
    folder = root / ('VAL_output_csv_' + name)
    candidates = []
    for seed in range(1, 11):
        path = folder / f'{dataset}_{name}_{seed}.csv'
        with path.open(encoding='utf-8-sig', newline='') as stream:
            delimiter = ';' if ';' in stream.readline() else ','
            stream.seek(0)
            for row in csv.DictReader(stream, delimiter=delimiter):
                score = float(row['best_fitness'])
                if not math.isfinite(score):
                    raise ValueError(f'Invalid fitness in {path}')
                candidates.append((score, seed, path.name, int(row['generation']), row['best_individual']))
    best = max(item[0] for item in candidates)
    for score, seed, name, generation, raw in candidates:
        if score == best and source_seed in (None, seed):
            return ast.literal_eval(raw), name, generation, score
    raise ValueError('The selected source seed does not contain a maximum fitness policy')


def transforms(size):
    import albumentations as A
    import cv2
    from albumentations.pytorch import ToTensorV2

    before = [A.Resize(size, size, interpolation=cv2.INTER_CUBIC)] if size == 224 else []
    after = [A.Resize(size, size, interpolation=cv2.INTER_CUBIC),
             A.Normalize(mean=(0.5,) * 3, std=(0.5,) * 3), ToTensorV2()]
    return before, after


def run(args, target, model, size, seeds):
    source = args.dataset
    policy, filename, generation, fitness = select_policy(
        args.root, source, args.model, args.source_seed)
    label = f'{source}_{args.model}_to_{target}_{model}_{size}_batch{args.batch_size}'
    print(label, filename, 'generation', generation, 'fitness', fitness, 'seeds', seeds)
    if args.dry_run:
        return

    # The dataset class is bound at import time. Run one target per process.
    os.environ.update(DATA_FLAG=target, RESNET_FLAG=model, RANDOM_SEARCH='false',
                      RESULTS_BASE_DIR=str(args.root))
    import numpy as np
    import torch
    from configs import config_base_val as base
    from dataset import data_processing_medmnist_val as loader
    import sl_evaluation_medmnist_val as evaluation

    if loader.DATA_FLAG != target or base.RESNET_FLAG != model:
        raise RuntimeError('Start a fresh process for each target')
    dest = args.output / label
    dest.mkdir(parents=True, exist_ok=False)
    cfg = base.config.copy()
    # Keep the original decoder at 28 pixels and restore the target size after crops.
    cfg.update(batch_size=args.batch_size, num_workers=0, dataset_transforms=lambda: transforms(size),
               experiment_name=label, epochs=100)
    datasets = loader.load_dataset_simple(policy, cfg)
    with (dest / 'results.csv').open('x', newline='') as stream:
        writer = csv.writer(stream, delimiter=';')
        writer.writerow(['Experiment', 'Seed', 'Val AUC', 'Val ACC', 'Test AUC', 'Test ACC',
                         'Policy Source', 'Generation', 'Fitness', 'Training seconds'])
        for seed in seeds:
            cfg['seed'] = seed
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            train, val, test = loader.create_data_loaders_simple(*datasets, cfg)
            net = cfg['model'](num_classes_downstream=cfg['num_classes'])
            start = time.monotonic()
            evaluation.train_sl(net, train, cfg)
            elapsed = time.monotonic() - start
            cm = dict(cfg['confusion_matrix_config'], print_confusion_matrix=False,
                      confusion_matrix_folder=str(dest))
            va, vu, *_ = evaluation.run_inference(net, val, cfg['device'], cm, cfg)
            cm['print_confusion_matrix'] = True
            ta, tu, *_ = evaluation.run_inference(net, test, cfg['device'], cm, cfg)
            writer.writerow([label, seed, vu, va, tu, ta, filename, generation, fitness, elapsed])
            stream.flush()
            del net


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('dataset', choices=DATASETS)
    cli.add_argument('model', choices=MODELS)
    cli.add_argument('--root', type=Path, default=Path(os.getenv('RESULTS_BASE_DIR', '.')))
    cli.add_argument('--output', type=Path, default=Path('transfer_results'))
    cli.add_argument('--batch-size', type=int, required=True, choices=(64, 128))
    cli.add_argument('--source-seed', type=int, choices=range(1, 11),
                     help='Choose a seed in case of tied best fitness')
    cli.add_argument('--dry-run', action='store_true', help='Check policy selection without training')
    return cli


if __name__ == '__main__':
    args = parser().parse_args()
    run(args, args.dataset, args.model, 224, (1, 2, 3, 4, 5))
