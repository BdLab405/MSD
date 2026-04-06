# Multi-Source Source-Free Domain Adaptation for Bearing Fault Diagnosis

This repository contains the official PyTorch implementation of our research on **Source-Free Multi-Source Domain Adaptation (SF-MSDA)** applied to industrial bearing fault diagnosis.

Our method focuses on privacy-preserving cross-domain diagnostics where source data is inaccessible during adaptation. It features a triple-weight fusion mechanism (Intra-domain, Inter-domain, and Proxy-perceptual weights) and a dynamic prototype-based pseudo-labeling strategy.

## Key Features

- **Source-Free & Privacy-Preserving:** Adapts pre-trained models to a target domain without requiring access to raw source vibration data.
- **Vibration-to-Spectrum Transformation:** Converts 1D vibration signals into 2D frequency-domain images using FFT to enhance fault signatures.
- **Triple-Weight Fusion:** * **Intra-domain Weight:** Eliminates classifier bias via feature-classifier cosine similarity.
  - **Proxy-Perceptual Weight:** Quantifies model suitability using Habitat Uncertainty (HU) and Habitat Density (HD).
  - **Inter-domain Weight:** Captures correlation and complementarity between different source models.
- **Dynamic Prototype Evolution:** Optimizes pseudo-labels using instance-specific centroids and Info-Max loss.

------

## Installation

### Prerequisites

- Python 3.8+
- PyTorch 1.13+
- CUDA 11.x (Recommended)
- NVIDIA Apex (for mixed precision training)

### Setup

Bash

```
# Install dependencies
pip install timm tqdm numpy torch torchvision

# Install Apex
git clone https://github.com/NVIDIA/apex
cd apex
pip install -v --disable-pip-version-check --no-cache-dir ./
```

------

## Dataset & Pre-training

### 1. Dataset Preparation

This experiment utilizes the **Paderborn University (PU) Bearing Dataset**.

1. Download the raw vibration data from the [PU Website](https://www.google.com/search?q=https://mb.uni-paderborn.de/en/kat/main-research/datacenter/bearing-datacenter).
2. Use your preprocessing scripts to apply FFT and convert 1D signals into 2D frequency maps.
3. Organize the data into the `dataset/` folder.

### 2. Source Model Training

Since this is a **source-free** approach, you must first train models on your source domains.

- **To train:** Edit the configuration in `SourceTrain.sh` and run:

  Bash

  ```
  bash SourceTrain.sh
  ```

- **To test source models:** ```bash

  python SourceTest.py --dset "PU(FFT)" --source "N15_M07_F04"

- Ensure the trained weights (`.pth`) are saved in `./source_model_weights/PU(FFT)/`.

------

## How to Run Adaptation

The main adaptation script uses PyTorch Distributed Data Parallel (DDP).

### 1. Recommended: Use `torchrun` (Modern Method)

This manages processes, ranks, and ports automatically.

**Single-GPU Launch:**

Bash

```
torchrun --nproc_per_node=1 main.py --cfg configs/swin_ens.yaml --dataset "PU(FFT)" --target "N15_M01_F04"
```

**Multi-GPU Parallel (e.g., 2 GPUs):**

Bash

```
torchrun --nproc_per_node=2 main.py --cfg configs/swin_ens.yaml --dataset "PU(FFT)" --target "N15_M01_F04"
```

### 2. Legacy: Use `python -m torch.distributed.launch`

For older environments (PyTorch < 1.10):

Bash

```
python -m torch.distributed.launch --nproc_per_node=1 main.py --cfg configs/swin_ens.yaml --target "N15_M01_F04"
```

### 3. Common Command Line Arguments

You can combine these "switches" in the command line:

- `--target`: Name of the target domain folder.
- `--batch-size`: Set batch size (default is 64; lower if VRAM is limited).
- `--devices`: Specify GPU device IDs.
- `--amp-opt-level`: Mixed precision level (default `O1`).
- `--epochs`: Number of adaptation epochs (default 100).

------

## Important Notes

- **Initial Run:** On the first execution for a new target, the script will perform a **one-time feature bank pre-computation** saved to `./my/{target}_bank.pth`. This is normal and may take a few minutes.
- **Config Files:** Ensure your specific model settings are correctly defined in `configs/swin_ens.yaml` before starting the adaptation.