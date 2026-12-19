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
| GNN, no RL (raw) | 0.312 ± 0.002 | [0.311, 0.314] | 0.215 ± 0.004 | 0.885 | 5 | 0.0004 |
| GNN, no RL + repair | 0.326 ± 0.001 | [0.325, 0.327] | 0.025 ± 0.000 | 0.000 | 5 | 0.0007 |
| MLP + PPO (RL, no GNN) | 0.354 ± 0.001 | [0.353, 0.355] | 0.025 ± 0.000 | 0.000 | 5 | 0.0441 |
| GNN + PPO (proposed) | 0.354 ± 0.004 | [0.351, 0.357] | 0.025 ± 0.000 | 0.000 | 5 | 0.0545 |
| GNN + PPO, no part context (ablation) | 0.498 ± 0.019 | [0.484, 0.512] | 0.025 ± 0.000 | 0.000 | 5 | 0.0351 |


### Cut ratio per graph family (id)

| Method | SBM | BA | RGG |
|---|---|---|---|
| Random balanced | 0.760 ± 0.004 | 0.761 ± 0.002 | 0.762 ± 0.005 |
| Greedy (LDG) | 0.534 | 0.588 | 0.289 |
| BFS fill | 0.653 | 0.711 | 0.384 |
| Spectral (raw) | 0.310 ± 0.002 | 0.423 ± 0.002 | 0.131 ± 0.003 |
| Spectral + repair | 0.316 ± 0.004 | 0.434 ± 0.002 | 0.196 ± 0.004 |
| KL bisection (METIS stand-in) | 0.318 ± 0.003 | 0.433 ± 0.002 | 0.195 ± 0.002 |
| GNN, no RL (raw) | 0.326 ± 0.002 | 0.443 ± 0.001 | 0.168 ± 0.003 |
| GNN, no RL + repair | 0.325 ± 0.001 | 0.444 ± 0.001 | 0.208 ± 0.003 |
| MLP + PPO (RL, no GNN) | 0.343 ± 0.003 | 0.478 ± 0.003 | 0.241 ± 0.002 |
| GNN + PPO (proposed) | 0.341 ± 0.008 | 0.478 ± 0.006 | 0.243 ± 0.004 |
| GNN + PPO, no part context (ablation) | 0.547 ± 0.023 | 0.625 ± 0.027 | 0.321 ± 0.009 |


## Unseen size n=200 (50 graphs per family)

| Method | Cut ratio (mean ± std over seeds) | 95% CI | Imbalance | Violation rate | Seeds | Time/graph (s) |
|---|---|---|---|---|---|---|
| Random balanced | 0.754 ± 0.000 | [0.753, 0.754] | 0.000 ± 0.000 | 0.000 | 5 | 0.0001 |
| Greedy (LDG) | 0.419 | [0.419, 0.419] | 0.040 | 0.000 | 1 | 0.0051 |
| BFS fill | 0.529 | [0.529, 0.529] | 0.040 | 0.000 | 1 | 0.0001 |
| Spectral (raw) | 0.254 ± 0.001 | [0.253, 0.254] | 0.252 ± 0.011 | 0.828 | 5 | 0.0079 |
| Spectral + repair | 0.266 ± 0.002 | [0.264, 0.267] | 0.037 ± 0.000 | 0.000 | 5 | 0.0086 |
| KL bisection (METIS stand-in) | 0.267 ± 0.001 | [0.265, 0.268] | 0.000 ± 0.000 | 0.000 | 5 | 0.0217 |
| GNN, no RL (raw) | 0.276 ± 0.001 | [0.275, 0.276] | 0.188 ± 0.002 | 0.837 | 5 | 0.0006 |
| GNN, no RL + repair | 0.279 ± 0.001 | [0.278, 0.279] | 0.038 ± 0.000 | 0.000 | 5 | 0.0015 |
| MLP + PPO (RL, no GNN) | 0.297 ± 0.006 | [0.293, 0.302] | 0.038 ± 0.001 | 0.000 | 5 | 0.1454 |
| GNN + PPO (proposed) | 0.295 ± 0.005 | [0.292, 0.299] | 0.038 ± 0.000 | 0.000 | 5 | 0.2273 |
| GNN + PPO, no part context (ablation) | 0.445 ± 0.022 | [0.428, 0.461] | 0.040 ± 0.000 | 0.000 | 5 | 0.1413 |


### Cut ratio per graph family (n200)

| Method | SBM | BA | RGG |
|---|---|---|---|
| Random balanced | 0.754 ± 0.003 | 0.753 ± 0.002 | 0.754 ± 0.002 |
| Greedy (LDG) | 0.542 | 0.549 | 0.167 |
| BFS fill | 0.666 | 0.692 | 0.229 |
| Spectral (raw) | 0.297 ± 0.001 | 0.397 ± 0.001 | 0.066 ± 0.001 |
| Spectral + repair | 0.301 ± 0.003 | 0.396 ± 0.002 | 0.100 ± 0.003 |
| KL bisection (METIS stand-in) | 0.301 ± 0.001 | 0.398 ± 0.001 | 0.100 ± 0.003 |
| GNN, no RL (raw) | 0.314 ± 0.001 | 0.417 ± 0.001 | 0.096 ± 0.004 |
| GNN, no RL + repair | 0.312 ± 0.001 | 0.411 ± 0.000 | 0.113 ± 0.003 |
| MLP + PPO (RL, no GNN) | 0.322 ± 0.008 | 0.433 ± 0.009 | 0.136 ± 0.004 |
| GNN + PPO (proposed) | 0.318 ± 0.007 | 0.436 ± 0.008 | 0.132 ± 0.002 |
| GNN + PPO, no part context (ablation) | 0.556 ± 0.023 | 0.591 ± 0.034 | 0.189 ± 0.017 |


## Unseen size n=500 (50 graphs per family)

| Method | Cut ratio (mean ± std over seeds) | 95% CI | Imbalance | Violation rate | Seeds | Time/graph (s) |
|---|---|---|---|---|---|---|
| Random balanced | 0.752 ± 0.001 | [0.751, 0.752] | 0.000 ± 0.000 | 0.000 | 5 | 0.0001 |
| Greedy (LDG) | 0.402 | [0.402, 0.402] | 0.048 | 0.000 | 1 | 0.0128 |
| BFS fill | 0.507 | [0.507, 0.507] | 0.048 | 0.000 | 1 | 0.0001 |
| Spectral (raw) | 0.253 ± 0.001 | [0.253, 0.253] | 0.185 ± 0.008 | 0.748 | 5 | 0.0895 |
| Spectral + repair | 0.256 ± 0.001 | [0.255, 0.257] | 0.042 ± 0.000 | 0.000 | 5 | 0.0923 |
| KL bisection (METIS stand-in) | 0.263 ± 0.001 | [0.262, 0.264] | 0.000 ± 0.000 | 0.000 | 5 | 0.0687 |
| GNN, no RL (raw) | 0.270 ± 0.001 | [0.269, 0.271] | 0.165 ± 0.008 | 0.797 | 5 | 0.0015 |
| GNN, no RL + repair | 0.268 ± 0.001 | [0.268, 0.269] | 0.044 ± 0.001 | 0.000 | 5 | 0.0036 |
| MLP + PPO (RL, no GNN) | 0.285 ± 0.006 | [0.280, 0.290] | 0.044 ± 0.001 | 0.000 | 5 | 0.5142 |
| GNN + PPO (proposed) | 0.283 ± 0.009 | [0.277, 0.291] | 0.044 ± 0.001 | 0.000 | 5 | 0.9680 |
| GNN + PPO, no part context (ablation) | 0.423 ± 0.021 | [0.405, 0.439] | 0.048 ± 0.000 | 0.000 | 5 | 0.7929 |


### Cut ratio per graph family (n500)

| Method | SBM | BA | RGG |
|---|---|---|---|
| Random balanced | 0.752 ± 0.001 | 0.751 ± 0.001 | 0.752 ± 0.001 |
| Greedy (LDG) | 0.542 | 0.554 | 0.111 |
| BFS fill | 0.670 | 0.690 | 0.159 |
| Spectral (raw) | 0.295 ± 0.000 | 0.423 ± 0.001 | 0.040 ± 0.000 |
| Spectral + repair | 0.296 ± 0.001 | 0.418 ± 0.001 | 0.055 ± 0.001 |
| KL bisection (METIS stand-in) | 0.301 ± 0.002 | 0.412 ± 0.001 | 0.074 ± 0.003 |
| GNN, no RL (raw) | 0.312 ± 0.001 | 0.437 ± 0.001 | 0.061 ± 0.002 |
| GNN, no RL + repair | 0.309 ± 0.001 | 0.429 ± 0.001 | 0.067 ± 0.002 |
| MLP + PPO (RL, no GNN) | 0.311 ± 0.005 | 0.456 ± 0.013 | 0.089 ± 0.005 |
| GNN + PPO (proposed) | 0.311 ± 0.005 | 0.456 ± 0.026 | 0.084 ± 0.002 |
| GNN + PPO, no part context (ablation) | 0.546 ± 0.029 | 0.595 ± 0.030 | 0.128 ± 0.015 |


## Paired Wilcoxon signed-rank on per-graph cut ratio (seed-averaged, in-distribution)

| A | B | mean cut A | mean cut B | A better on # graphs | of | Wilcoxon p (no correction) |
|---|---|---|---|---|---|---|
| GNN + PPO (proposed) | MLP + PPO (RL, no GNN) | 0.354 | 0.354 | 67 | 150 | 0.88 |
| GNN + PPO (proposed) | GNN + PPO, no part context (ablation) | 0.354 | 0.498 | 150 | 150 | 2.3e-26 |
| GNN + PPO (proposed) | Greedy (LDG) | 0.354 | 0.470 | 143 | 150 | 9.3e-26 |
| GNN + PPO (proposed) | GNN, no RL + repair | 0.354 | 0.326 | 16 | 150 | 9.4e-19 |
| GNN + PPO (proposed) | KL bisection (METIS stand-in) | 0.354 | 0.315 | 8 | 150 | 8.7e-25 |
| MLP + PPO (RL, no GNN) | Greedy (LDG) | 0.354 | 0.470 | 145 | 150 | 6.3e-26 |

Lower cut ratio is better. p-values are uncorrected.


## Reward-weight sensitivity (GNN+PPO, weighted mode, capacity slack 0.5, in-distribution test)

| beta | Cut ratio | Imbalance | Seeds |
|---|---|---|---|
| 0.0 | 0.327 ± 0.010 | 0.451 ± 0.016 | 3 |
| 1.0 | 0.410 ± 0.023 | 0.161 ± 0.014 | 3 |
| 5.0 | 0.590 ± 0.047 | 0.047 ± 0.017 | 3 |


## Inference time per graph in seconds (learned models: batch size 1, CPU, mean of 10 graphs; heuristics: mean over all test graphs and seeds)

| Method | id | n200 | n500 |
|---|---|---|---|
| Random balanced | 0.0 | 0.0001 | 0.0001 |
| Greedy (LDG) | 0.0017 | 0.0051 | 0.0128 |
| BFS fill | 0.0 | 0.0001 | 0.0001 |
| Spectral (raw) | 0.0026 | 0.0079 | 0.0895 |
| Spectral + repair | 0.0029 | 0.0086 | 0.0923 |
| KL bisection (METIS stand-in) | 0.006 | 0.0217 | 0.0687 |
| GNN, no RL (raw) | 0.0004 | 0.0006 | 0.0015 |
| GNN, no RL + repair | 0.0007 | 0.0015 | 0.0036 |
| MLP + PPO (RL, no GNN) | 0.0441 | 0.1454 | 0.5142 |
| GNN + PPO (proposed) | 0.0545 | 0.2273 | 0.968 |
| GNN + PPO, no part context (ablation) | 0.0351 | 0.1413 | 0.7929 |


## Training cost (constrained-mode runs; mean per run)

| method | params | runs | env_steps | train_minutes |
|---|---|---|---|---|
| gnn_ppo | 34692 | 5 | 301077.6 | 8.6 |
| gnn_ppo_noctx | 22341 | 5 | 301077.6 | 7.4 |
| gnn_sup | 17284 | 5 | 0.0 | 0.4 |
| mlp_ppo | 26500 | 5 | 301077.6 | 4.4 |
