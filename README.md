# Advanced Machine Learning - Assignment 1

**Course:** AML
**Student ID suffix:** 2807  
**Random seed:** 2807  
**MLP hidden size:** 170

## Project Overview

This repository contains the implementation and experiments for Advanced Machine Learning Assignment 1.

The project covers neural network components implemented from scratch using NumPy, convolutional neural network operations, PyTorch-based image classification, and ReLU decision-region analysis on the German Traffic Sign Recognition Benchmark (GTSRB).

## Project Structure

```text
assignment-1/
├── notebooks/
│   ├── 00_Data_Preparation.ipynb
│   ├── 01_NumPy_MLP.ipynb
│   ├── 02_NumPy_MLP_Training.ipynb
│   ├── 11_conv2d_validation.ipynb
│   ├── 12_NumPy_CNN.ipynb
│   ├── 13_PyTorch_CNN.ipynb
│   ├── 14_ReLU_Geometry.ipynb
│   └── 15_Experiment_Results.ipynb
├── src/
│   ├── layers.py
│   ├── losses.py
│   ├── optimizers.py
│   ├── mlp.py
│   ├── conv.py
│   ├── pooling.py
│   └── cnn.py
├── tests/
├── experiments/
│   ├── balanced_cnn/
│   └── experiment logs and summaries
├── results/
├── requirements.txt
└── README.md
```

## Implemented Components

### NumPy Neural Network (B1)

- Fully connected layers
- ReLU activation
- Dropout
- Batch Normalization
- Numerically stable Softmax Cross-Entropy
- L2 regularization
- SGD with momentum
- Adam optimizer
- Learning rate scheduling
- Numerical gradient checking

### NumPy CNN (B2)

- Convolution using `im2col` and `col2im`
- Max pooling
- Forward and backward propagation
- Numerical gradient checking
- Comparison with PyTorch implementations

### PyTorch CNN (B3)

A CNN classifier was implemented and trained on GTSRB.

Experiments included:
- Baseline training
- Strong data augmentation
- Mild data augmentation
- Class-imbalance handling using weighted sampling
- Validation-based checkpoint selection
- Official test-set evaluation

### ReLU Geometry (B4)

- Comparison of networks with different hidden-layer widths
- Analysis of linear regions during training
- Comparison of one-hidden-layer and two-hidden-layer architectures
- Verification of affine mappings within activation regions

## Experimental Results

### NumPy CNN

The best validation accuracy achieved was **90.47%**, using dropout probability 0.6.

### PyTorch CNN - Official Test Results

| Metric | Mild CNN | Balanced CNN |
|---|---:|---:|
| Test accuracy | 97.9731% | **98.3135%** |
| Correct predictions | 12,374 | **12,417** |
| Test loss | 0.0690 | **0.0619** |
| Test samples | 12,630 | 12,630 |

The Balanced CNN improved test accuracy by 0.3404 percentage points compared with the Mild CNN.

The required target accuracy of 98.85% was not reached.

### Balanced CNN - Validation

- Best validation accuracy: 99.9062%
- Best epoch: 28
- Training time: 76.21 seconds
- Balanced validation accuracy: 99.8642%

Validation and official test results are reported separately.

## Dataset

The project uses the German Traffic Sign Recognition Benchmark (GTSRB).

- 43 traffic sign classes
- RGB images resized to 32 × 32
- Training and validation split based on the project configuration
- Random seed: 2807

The dataset is downloaded locally and is not committed to Git.

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running Tests

Run the test suite from the project root:

```bash
python -m pytest -v
```

The current test suite contains 27 tests covering NumPy layers, convolution, pooling, and gradient-related behavior.

## Reproducibility

- Random seed: `2807`
- NumPy and PyTorch implementations
- GPU acceleration when CUDA is available
- Experiment histories and selected checkpoints are stored separately
- Best models are selected using validation performance
- Training histories and evaluation summaries are saved in the `experiments/` directory

Run notebooks in numerical order where applicable. Some notebooks require the locally downloaded GTSRB dataset.

## Notes

Downloaded datasets, virtual environments, generated caches, and large model checkpoints are excluded from version control.

Source code, notebooks, experime    nt logs, and relevant project documentation are tracked in Git.

### Bug 1: Input Tensor Shape Mismatch

**Before:** The PyTorch implementation received image tensors in NCHW format `(batch_size, 3, 32, 32)`, while the NumPy MLP expected flattened feature vectors of size 3072. This caused an input dimension mismatch in the first fully connected layer.

**After:** Added an explicit flattening operation before the first fully connected layer, converting each image into a vector of 3072 features.

**Verification:** The forward-pass comparison between NumPy and PyTorch produced a maximum absolute error of `7.02e-14`, satisfying the `1e-6` tolerance.

### Bug 2: Inconsistent Dropout and BatchNorm Computation

**Before:** The NumPy and PyTorch implementations could generate different Dropout masks and use different BatchNorm execution conditions. Consequently, direct output and gradient comparisons were not reliable.

**After:** Synchronized the model parameters, used the same Dropout mask in both implementations, aligned BatchNorm training mode, and performed the comparison using float64 precision.

**Verification:** The maximum loss difference was `4.13e-11`, and the maximum gradient difference was `2.61e-15`. All parameter and gradient comparisons passed the `1e-6` tolerance.