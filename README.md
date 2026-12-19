# Project 3: Multi-Objective Graph Partitioning Using GNN + RL

## Team
- TODO: names / IDs

## Overview
TODO: short description of the approach (to be filled after planning).

## Requirements
- Python 3.10+, PyTorch, PyTorch Geometric, Gymnasium, Stable-Baselines3, NetworkX, TensorBoard
- GPU recommended (CUDA)

## Installation
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Datasets
TODO: dataset names and download links.

## Usage
```powershell
python scripts/prepare_data.py --config configs/default.yaml
python scripts/train.py --config configs/default.yaml
python scripts/evaluate.py --config configs/default.yaml
python scripts/run_baselines.py --config configs/default.yaml
python scripts/plot_results.py
```

## Reproducibility
Seeds are set in `configs/default.yaml`; checkpoints are saved to `checkpoints/`.

## Project layout
`configs/` configs, `src/gnnrl/` library code (data, envs, models, agents, baselines, utils), `scripts/` entry points, `results/` logs and figures, `docs/` notes.

## Attribution
- Reused code: TODO
- AI assistance: Claude (Anthropic) used for project scaffolding; list further uses here.
