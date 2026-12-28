# DAOP: Data Augmentation Optimiser (Supervised Learning)

This repository contains an implementation of the **Data Augmentation Optimiser (DAOP)** framework applied to **Supervised Learning** on the **MedMNIST v2** benchmark.

DAOP evolves data augmentation policies. Each policy stays fixed during a training run. We use validation accuracy to select policies for the next generation.

---

## Framework Overview

DAOP is composed of three main modules:

- The **ES Module** evolves augmentation policies using an evolutionary strategy
- The **DA Module** applies the selected operations during training
- The **ML Module** trains the classifier and returns validation accuracy as fitness


![DAOP Framework Schema](EsquemaDAOP.png)

The experiments cover the following datasets and models.

- MedMNIST datasets (BreastMNIST, DermaMNIST, PneumoniaMNIST, OrganCMNIST)
- ResNet-18 and ResNet-50 architectures
- Policy search at 28 × 28 pixels

---

## Installation

### Prerequisites
- Python 3.11
- CUDA-capable GPU (recommended)

### Step 1. Create a Virtual Environment (recommended)

```bash
# Using conda
conda create -n daop_sl python=3.11
conda activate daop_sl

# Or using venv
python -m venv daop_env
source daop_env/bin/activate  # Windows: daop_env\Scripts\activate
```

### Step 2. Install dependencies

```bash
pip install -r requirements.txt
```

For GPU support, check the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

---

## Running Experiments

By default, DAOP runs on BreastMNIST with ResNet-18 using seeds 1 to 10.

```bash
python main_sl_medmnist_val.py
```

To run a single seed, add its number.

```bash
python main_sl_medmnist_val.py 1
```

## Configuration & Setup

The settings are in `configs/config_base_val.py`. You can also set them in the terminal. For example, to run Random Search on PneumoniaMNIST with ResNet-18, use

```bash
DATA_FLAG=pneumoniamnist RESNET_FLAG=resnet18 RANDOM_SEARCH=true python main_sl_medmnist_val.py 1
```

Set `RANDOM_SEARCH=false` for DAOP. The number of classes is set automatically. Add `--dry-run` to check the settings without training.

## Transfer experiments

Use the ten DAOP search CSV files for the source dataset and model. The first example resizes the original images to 224 × 224 pixels using bicubic interpolation. The second changes the model. Change the target dataset to test transfer across datasets.

```bash
python run_transfer.py breastmnist resnet18 --batch-size 64 --source-seed 7 --dry-run
python run_transfer_tests.py breastmnist resnet18 breastmnist resnet50 --batch-size 128 --dry-run
```

These examples check the policy without training. Set the batch size for your run and remove `--dry-run` to train. Use `--root` for the search directory. Results go to `transfer_results/`.

The scripts select the highest validation fitness. Ties use the lowest seed unless you supply `--source-seed`. Seed 7 matches the archived BreastMNIST ResNet-18 resolution experiment. The batch sizes above are examples.

## Relation to the Original DAOP Framework (SSL)

DAOP4SSL was originally developed for self-supervised learning. This version uses supervised learning for medical image classification.

## Troubleshooting

**CUDA Out of Memory:**

Reduce `config['batch_size']` in `configs/config_base_val.py`.

**Check CUDA availability:**
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

**Verify GPU usage:**
```bash
nvidia-smi
```
