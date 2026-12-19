# Results (all numbers computed from results/runs/*/eval.csv)


## In-distribution test (n in 50-100; 50 graphs per family)

| Method | Cut ratio (mean ± std over seeds) | 95% CI | Imbalance | Violation rate | Seeds | Time/graph (s) |
|---|---|---|---|---|---|---|
| Random balanced | 0.761 ± 0.002 | [0.759, 0.763] | 0.019 ± 0.000 | 0.000 | 5 | 0.0000 |
| Greedy (LDG) | 0.470 | [0.470, 0.470] | 0.025 | 0.000 | 1 | 0.0017 |
| BFS fill | 0.583 | [0.583, 0.583] | 0.025 | 0.000 | 1 | 0.0000 |
| Spectral (raw) | 0.288 ± 0.002 | [0.286, 0.289] | 0.281 ± 0.014 | 0.851 | 5 | 0.0026 |
| Spectral + repair | 0.315 ± 0.002 | [0.314, 0.317] | 0.025 ± 0.000 | 0.000 | 5 | 0.0029 |
| KL bisection (METIS stand-in) | 0.315 ± 0.001 | [0.315, 0.316] | 0.019 ± 0.000 | 0.000 | 5 | 0.0060 |
| GNN, no RL (raw) | 0.314 | [0.314, 0.314] | 0.239 | 0.887 | 1 | 0.0005 |
| GNN, no RL + repair | 0.329 | [0.329, 0.329] | 0.025 | 0.000 | 1 | 0.0007 |
| MLP + PPO (RL, no GNN) | 0.424 | [0.424, 0.424] | 0.025 | 0.000 | 1 | 0.0463 |
| GNN + PPO (proposed) | 0.414 | [0.414, 0.414] | 0.025 | 0.000 | 1 | 0.0570 |
| GNN + PPO, no part context (ablation) | 0.567 | [0.567, 0.567] | 0.025 | 0.000 | 1 | 0.0484 |


### Cut ratio per graph family (id)

| Method | SBM | BA | RGG |
|---|---|---|---|
| Random balanced | 0.760 ± 0.004 | 0.761 ± 0.002 | 0.762 ± 0.005 |
| Greedy (LDG) | 0.534 | 0.588 | 0.289 |
| BFS fill | 0.653 | 0.711 | 0.384 |
| Spectral (raw) | 0.310 ± 0.002 | 0.423 ± 0.002 | 0.131 ± 0.003 |
| Spectral + repair | 0.316 ± 0.004 | 0.434 ± 0.002 | 0.196 ± 0.004 |
| KL bisection (METIS stand-in) | 0.318 ± 0.003 | 0.433 ± 0.002 | 0.195 ± 0.002 |
| GNN, no RL (raw) | 0.325 | 0.450 | 0.166 |
| GNN, no RL + repair | 0.324 | 0.450 | 0.212 |
| MLP + PPO (RL, no GNN) | 0.448 | 0.563 | 0.261 |
| GNN + PPO (proposed) | 0.461 | 0.520 | 0.260 |
| GNN + PPO, no part context (ablation) | 0.617 | 0.706 | 0.380 |


## Unseen size n=200 (50 graphs per family)

| Method | Cut ratio (mean ± std over seeds) | 95% CI | Imbalance | Violation rate | Seeds | Time/graph (s) |
|---|---|---|---|---|---|---|
| Random balanced | 0.754 ± 0.000 | [0.753, 0.754] | 0.000 ± 0.000 | 0.000 | 5 | 0.0001 |
| Greedy (LDG) | 0.419 | [0.419, 0.419] | 0.040 | 0.000 | 1 | 0.0051 |
| BFS fill | 0.529 | [0.529, 0.529] | 0.040 | 0.000 | 1 | 0.0001 |
| Spectral (raw) | 0.254 ± 0.001 | [0.253, 0.254] | 0.252 ± 0.011 | 0.828 | 5 | 0.0079 |
| Spectral + repair | 0.266 ± 0.002 | [0.264, 0.267] | 0.037 ± 0.000 | 0.000 | 5 | 0.0086 |
| KL bisection (METIS stand-in) | 0.267 ± 0.001 | [0.265, 0.268] | 0.000 ± 0.000 | 0.000 | 5 | 0.0217 |
| GNN, no RL (raw) | 0.276 | [0.276, 0.276] | 0.223 | 0.840 | 1 | 0.0006 |
| GNN, no RL + repair | 0.280 | [0.280, 0.280] | 0.038 | 0.000 | 1 | 0.0012 |
| MLP + PPO (RL, no GNN) | 0.371 | [0.371, 0.371] | 0.040 | 0.000 | 1 | 0.1581 |
| GNN + PPO (proposed) | 0.360 | [0.360, 0.360] | 0.039 | 0.000 | 1 | 0.2354 |
| GNN + PPO, no part context (ablation) | 0.517 | [0.517, 0.517] | 0.040 | 0.000 | 1 | 0.1981 |


### Cut ratio per graph family (n200)

| Method | SBM | BA | RGG |
|---|---|---|---|
| Random balanced | 0.754 ± 0.003 | 0.753 ± 0.002 | 0.754 ± 0.002 |
| Greedy (LDG) | 0.542 | 0.549 | 0.167 |
| BFS fill | 0.666 | 0.692 | 0.229 |
| Spectral (raw) | 0.297 ± 0.001 | 0.397 ± 0.001 | 0.066 ± 0.001 |
| Spectral + repair | 0.301 ± 0.003 | 0.396 ± 0.002 | 0.100 ± 0.003 |
| KL bisection (METIS stand-in) | 0.301 ± 0.001 | 0.398 ± 0.001 | 0.100 ± 0.003 |
| GNN, no RL (raw) | 0.315 | 0.417 | 0.097 |
| GNN, no RL + repair | 0.313 | 0.411 | 0.116 |
| MLP + PPO (RL, no GNN) | 0.459 | 0.509 | 0.145 |
| GNN + PPO (proposed) | 0.478 | 0.448 | 0.153 |
| GNN + PPO, no part context (ablation) | 0.606 | 0.691 | 0.255 |


## Unseen size n=500 (50 graphs per family)

| Method | Cut ratio (mean ± std over seeds) | 95% CI | Imbalance | Violation rate | Seeds | Time/graph (s) |
|---|---|---|---|---|---|---|
| Random balanced | 0.752 ± 0.001 | [0.751, 0.752] | 0.000 ± 0.000 | 0.000 | 5 | 0.0001 |
| Greedy (LDG) | 0.402 | [0.402, 0.402] | 0.048 | 0.000 | 1 | 0.0128 |
| BFS fill | 0.507 | [0.507, 0.507] | 0.048 | 0.000 | 1 | 0.0001 |
| Spectral (raw) | 0.253 ± 0.001 | [0.253, 0.253] | 0.185 ± 0.008 | 0.748 | 5 | 0.0895 |
| Spectral + repair | 0.256 ± 0.001 | [0.255, 0.257] | 0.042 ± 0.000 | 0.000 | 5 | 0.0923 |
| KL bisection (METIS stand-in) | 0.263 ± 0.001 | [0.262, 0.264] | 0.000 ± 0.000 | 0.000 | 5 | 0.0687 |
| GNN, no RL (raw) | 0.272 | [0.272, 0.272] | 0.193 | 0.800 | 1 | 0.0020 |
| GNN, no RL + repair | 0.270 | [0.270, 0.270] | 0.045 | 0.000 | 1 | 0.0045 |
| MLP + PPO (RL, no GNN) | 0.356 | [0.356, 0.356] | 0.045 | 0.000 | 1 | 0.5691 |
| GNN + PPO (proposed) | 0.345 | [0.345, 0.345] | 0.046 | 0.000 | 1 | 1.4672 |
| GNN + PPO, no part context (ablation) | 0.506 | [0.506, 0.506] | 0.048 | 0.000 | 1 | 1.3732 |


### Cut ratio per graph family (n500)

| Method | SBM | BA | RGG |
|---|---|---|---|
| Random balanced | 0.752 ± 0.001 | 0.751 ± 0.001 | 0.752 ± 0.001 |
| Greedy (LDG) | 0.542 | 0.554 | 0.111 |
| BFS fill | 0.670 | 0.690 | 0.159 |
| Spectral (raw) | 0.295 ± 0.000 | 0.423 ± 0.001 | 0.040 ± 0.000 |
| Spectral + repair | 0.296 ± 0.001 | 0.418 ± 0.001 | 0.055 ± 0.001 |
| KL bisection (METIS stand-in) | 0.301 ± 0.002 | 0.412 ± 0.001 | 0.074 ± 0.003 |
| GNN, no RL (raw) | 0.311 | 0.439 | 0.064 |
| GNN, no RL + repair | 0.310 | 0.430 | 0.069 |
| MLP + PPO (RL, no GNN) | 0.472 | 0.499 | 0.096 |
| GNN + PPO (proposed) | 0.478 | 0.452 | 0.104 |
| GNN + PPO, no part context (ablation) | 0.608 | 0.714 | 0.196 |


## Paired Wilcoxon signed-rank on per-graph cut ratio (seed-averaged, in-distribution)

| A | B | mean cut A | mean cut B | A better on # graphs | of | Wilcoxon p (no correction) |
|---|---|---|---|---|---|---|
| GNN + PPO (proposed) | MLP + PPO (RL, no GNN) | 0.414 | 0.424 | 81 | 150 | 0.0043 |
| GNN + PPO (proposed) | GNN + PPO, no part context (ablation) | 0.414 | 0.567 | 150 | 150 | 2.3e-26 |
| GNN + PPO (proposed) | Greedy (LDG) | 0.414 | 0.470 | 121 | 150 | 1.4e-19 |
| GNN + PPO (proposed) | GNN, no RL + repair | 0.414 | 0.329 | 12 | 150 | 6.1e-24 |
| GNN + PPO (proposed) | KL bisection (METIS stand-in) | 0.414 | 0.315 | 2 | 150 | 3.2e-26 |
| MLP + PPO (RL, no GNN) | Greedy (LDG) | 0.424 | 0.470 | 126 | 150 | 2.1e-19 |

Lower cut ratio is better. p-values are uncorrected.


## Reward-weight sensitivity (GNN+PPO, weighted mode, capacity slack 0.5, in-distribution test)

| beta | Cut ratio | Imbalance | Seeds |
|---|---|---|---|
| 1.0 | 0.353 | 0.290 | 1 |


## Inference time per graph in seconds (learned models: batch size 1, CPU, mean of 10 graphs; heuristics: mean over all test graphs and seeds)

| Method | id | n200 | n500 |
|---|---|---|---|
| Random balanced | 0.0 | 0.0001 | 0.0001 |
| Greedy (LDG) | 0.0017 | 0.0051 | 0.0128 |
| BFS fill | 0.0 | 0.0001 | 0.0001 |
| Spectral (raw) | 0.0026 | 0.0079 | 0.0895 |
| Spectral + repair | 0.0029 | 0.0086 | 0.0923 |
| KL bisection (METIS stand-in) | 0.006 | 0.0217 | 0.0687 |
| GNN, no RL (raw) | 0.0005 | 0.0006 | 0.002 |
| GNN, no RL + repair | 0.0007 | 0.0012 | 0.0045 |
| MLP + PPO (RL, no GNN) | 0.0463 | 0.1581 | 0.5691 |
| GNN + PPO (proposed) | 0.057 | 0.2354 | 1.4672 |
| GNN + PPO, no part context (ablation) | 0.0484 | 0.1981 | 1.3732 |


## Training cost (constrained-mode runs; mean per run)

| method | params | runs | env_steps | train_minutes |
|---|---|---|---|---|
| gnn_ppo | 30596 | 1 | 7200.0 | 0.4 |
| gnn_ppo_noctx | 22341 | 1 | 7200.0 | 0.4 |
| gnn_sup | 17284 | 1 | 0.0 | 0.9 |
| mlp_ppo | 22404 | 1 | 7200.0 | 0.2 |
