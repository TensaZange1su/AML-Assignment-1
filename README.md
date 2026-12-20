# Advanced Machine Learning — Assignment 1

**Course:** AML52-EN  
**Student ID suffix:** 2807  
**Random seed:** 2807  
**MLP hidden size:** 170

## Project Overview

This repository contains the implementation and experiments for Advanced Machine Learning Assignment 1.

The project covers neural network components implemented from scratch using NumPy, convolutional neural network operations, and image classification on the German Traffic Sign Recognition Benchmark (GTSRB).

## Project Structure

```text
assignment-1/
├── notebooks/
│   ├── 00_Data_Preparation.ipynb
│   ├── 01_NumPy_MLP.ipynb
│   ├── 02_NumPy_MLP_Training.ipynb
│   ├── 11_conv2d_validation.ipynb
│   ├── 12_NumPy_CNN.ipynb
│   └── 13_PyTorch_CNN.ipynb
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
│   ├── checkpoints/
│   └── experiment logs and summaries
├── results/
├── requirements.txt
└── README.md
```

## Implemented Components

### NumPy Neural Network

- Fully connected layers
- ReLU activation
- Dropout
- Batch Normalization
- Softmax Cross-Entropy loss
- L2 regularization
- SGD with momentum
- Adam optimizer
- Learning rate scheduling

### NumPy CNN

- Convolutional layer using `im2col` and `col2im`
- Max pooling
- Forward and backward propagation
- Gradient checking
- Comparison with PyTorch implementations

### PyTorch CNN

A CNN classifier was implemented and trained on GTSRB using PyTorch.

Experiments included:
- Baseline training
- Strong data augmentation
- Mild data augmentation
- Validation-based checkpoint selection
- Final test-set evaluation

## Experimental Results

### NumPy CNN

The best validation accuracy achieved was:

**90.47%**

This result was obtained using dropout with probability 0.6.

### PyTorch CNN

The best model was obtained with mild data augmentation.

| Metric | Result |
|---|---:|
| Best validation accuracy | 98.37% |
| Test accuracy | 97.97% |
| Test samples | 12,630 |
| Correct predictions | 12,374 |

The target test accuracy of 98.85% was not reached.

## Dataset

The project uses the German Traffic Sign Recognition Benchmark (GTSRB).

- 43 traffic sign classes
- RGB images resized to 32 × 32
- Training and validation split based on track identifiers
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

## Reproducibility

- Random seed: `2807`
- NumPy and PyTorch implementations
- GPU acceleration when CUDA is available
- Experiment histories and selected checkpoints are stored separately
- Best models are selected using validation performance

Run notebooks in numerical order where applicable. Some notebooks require the locally downloaded GTSRB dataset.

## Notes

Downloaded datasets, virtual environments, generated caches, and large model checkpoints are excluded from version control.

Source code, notebooks, experiment logs, and relevant project documentation are tracked in Git.