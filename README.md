# Project 3: Multi-Objective Graph Partitioning Using GNN + RL

Sequential node assignment to k = 4 balanced parts, learned with masked PPO on top of a GraphSAGE
encoder, compared against heuristics, an RL agent without a GNN, and a GNN trained without RL.
This is the **one-night "crunch" version** of the project: small graphs, short training runs, 5 seeds.
All numbers in `results/` are produced by the scripts below; nothing is copied by hand.

## Team
- TODO: names / IDs

## What is implemented
| Component | Where | Notes |
|---|---|---|
| Synthetic graphs: stochastic block model, Barabási–Albert, random geometric | `src/gnnrl/data/graphs.py` | unit node/edge weights, connected, fixed seeds |
| Batched sequential environment with action masking | `src/gnnrl/envs/partition_env.py` | nodes arrive in BFS order from the highest-degree node; mask removes full parts |
| GraphSAGE (PyG `DenseSAGEConv`) / per-node MLP actor-critic | `src/gnnrl/models/policy.py` | same head and parameters for both encoders |
| Masked PPO (clipped objective, group-relative advantage) | `src/gnnrl/agents/ppo.py` | |
| Heuristics: random, greedy (LDG), BFS fill, spectral, spectral + repair, KL bisection | `src/gnnrl/baselines/classical.py` | |
| GNN without RL (normalised-cut + balance loss, argmax rounding) | `GNNSup` in `policy.py` | reported raw and with a balance repair |
| Entry points | `scripts/` | `prepare_data.py`, `train.py`, `run_all.py`, `run_baselines.py`, `plot_results.py` |

**Objectives.** Every table reports the three objectives separately: edge-cut ratio (cut edges / all edges),
imbalance (max part size / mean part size − 1) and capacity-violation rate. Constrained mode (main comparison):
capacity `max(ceil(n/k), floor(1.05 n/k))` enforced by the action mask, reward = −(newly cut edges / total edges).
Weighted mode (sensitivity study): capacity slack 0.5, reward = −(Δcut + β·Δ(max load / ideal load)), β ∈ {0, 1, 5}.

**Policy head.** For the current node the head scores each part from the node embedding, the mean embedding of the
nodes already in that part, the part's load, the fraction of the node's assigned neighbours in that part and an
elementwise product of node and part embeddings. A linear skip over (neighbour fraction, relative load) is
initialised to a greedy-like prior (weights 6 and −3) and is trained like all other parameters. The prior is
shared by GNN+PPO and MLP+PPO, and the untrained policy's validation score is logged as `iter 0` in every
`results/runs/*/log.csv` (it is never used as the selected checkpoint). The ablation `gnn_ppo_noctx` removes the part
context and the skip (a plain linear head on the node embedding).

## Installation (Windows, RTX 5050 = Blackwell, needs CUDA 12.8 builds)
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # a CPU-only wheel also works: all runs use the CPU
pip install torch-geometric            # pure Python; the optional compiled extensions are NOT needed
pip install -r requirements.txt
```
Experiments were run with Python 3.14, torch 2.11.0+cu128, torch-geometric 2.8.1 on a Ryzen AI 5 340 (6 cores).
The workload is many tiny batched steps, so it is CPU-bound; the reported runs used the CPU (`--device cpu`).
METIS (`pymetis`) has no Python 3.14 wheel and failed to build here, so **"KL bisection" (recursive
Kernighan–Lin via NetworkX) is used as the METIS stand-in** and is labelled as such everywhere.

## Reproduce everything
```powershell
python scripts/prepare_data.py                      # graphs -> data/processed/*.pkl (seconds)
python scripts/run_baselines.py                     # heuristics on all test sets (~10 min)
python scripts/run_all.py --workers 3 --threads 2   # all learned runs (resumable); ~1 h on a 6-core laptop
python scripts/plot_results.py                      # tables -> results/tables, figures -> results/figures
python -m pytest tests -q                           # environment / mask / reward consistency test
```
Single run example: `python scripts/train.py --method gnn_ppo --seed 0` (methods: `gnn_ppo`, `mlp_ppo`,
`gnn_ppo_noctx`, `gnn_sup`; `--mode weighted --beta 1.0` for the sensitivity study). Hyper-parameters are in
`configs/default.yaml`; `--set ppo.lr=0.0001` overrides them. Per-run outputs: `results/runs/<tag>/{log.csv,eval.csv,summary.json}`.

## Data
Synthetic only (no download needed): per family 300 training graphs (n ∈ [50,100]), 30 validation, 50 test, plus 50 test
graphs each at the unseen sizes n = 200 and n = 500; generator seeds are in the config. Real graphs (SNAP,
Network Repository) were **not** run in this version.

## Scope actually run (what was cut from the full plan)
No hyper-parameter search (one shared PPO configuration, tuned briefly on the validation set with a separate
seed), 300k environment steps per PPO run, 5 seeds (3 for the β study at 100k steps), one ablation, unseen sizes
200 and 500 only, no real graphs, no noise tests, no Holm correction. METIS replaced by KL bisection.

## Results
See `results/tables/RESULTS.md` (all tables), `results/tables/*.csv` and `results/figures/*.png`.

Headline (in-distribution test, cut ratio, lower is better, mean ± std over 5 seeds): random 0.761, greedy 0.470,
GNN+PPO 0.354 ± 0.004, MLP+PPO 0.354 ± 0.001 (no measurable GNN advantage, Wilcoxon p = 0.88), GNN without RL + repair
0.326, KL bisection 0.315, spectral + repair 0.315. At this budget the RL policies beat greedy and random but not the
classical or supervised-GNN partitions, and they are 10-1000x slower at inference. The per-part context in the policy
head matters a lot (ablation 0.498). The same ordering holds on unseen sizes n = 200 and 500. The beta study shows a
monotone cut-vs-imbalance trade-off (3 seeds). The GNN-vs-MLP comparison is a tie in this version.

## Reproducibility
Seeds are fixed per run; checkpoints are saved to `checkpoints/` (git-ignored); per-graph raw results are in
`results/runs/*/eval.csv`.

## Attribution
- Reused libraries: PyTorch, PyTorch Geometric (`DenseSAGEConv`), NetworkX, SciPy, scikit-learn, pandas, matplotlib.
- AI assistance: the code, experiment design and this README were written with Claude (Anthropic) under the team's direction.
