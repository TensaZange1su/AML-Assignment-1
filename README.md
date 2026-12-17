# Advanced Machine Learning — Assignment 1

Student ID suffix: **2807**  
Variant hidden size: **H = 170**

## Project structure

- `notebooks/` — assignment walkthrough and experiment notebook.
- `src/` — reusable implementation modules (added in later milestones).
- `data/` — downloaded datasets; excluded from Git.
- `experiments/` — CSV experiment logs.
- `results/plots/` — generated figures.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Open `notebooks/AML_Assignment1_2807.ipynb` in Jupyter and run the setup cells first.
The GTSRB download and full training runs are intentionally started by the user.

## Reproducibility

The assignment seed is `2807`. Do not commit downloaded datasets, virtual environments,
model checkpoints, or generated cache files. Commit source code, notebook changes,
experiment logs, and selected plots required for the report.

## Progress

- [x] Milestone 1: project structure and dataset setup
- [ ] Milestone 2: NumPy parameter and fully connected layers
- [ ] Milestone 3: ReLU, Dropout, BatchNorm
- [ ] Milestone 4: loss functions and regularisation
