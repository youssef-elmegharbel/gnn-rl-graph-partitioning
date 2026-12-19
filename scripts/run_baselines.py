"""Heuristic baselines on every test setting: random, greedy (LDG), spectral (+repair), KL recursive
bisection (METIS substitute). Writes results/runs/baselines/eval.csv (per graph, with runtime)."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gnnrl.baselines.classical import bfs_fill, greedy_ldg, kl_recursive, random_balanced, repair, spectral  # noqa: E402
from gnnrl.data.graphs import load_split  # noqa: E402
from gnnrl.utils.common import load_cfg  # noqa: E402
from gnnrl.utils.metrics import partition_metrics  # noqa: E402

SETTINGS = {"id": "test_id", "n200": "test_200", "n500": "test_500"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="results/runs/baselines")
    ap.add_argument("--settings", default="id,n200,n500")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    k, eps = cfg["k"], cfg["eps"]
    proc = Path(cfg["data"]["processed"])
    seeds = cfg["seeds"]
    rows = []

    def add(method, seed, setting, gi, r, asg, dt, eps_label=eps):
        m = partition_metrics(r["edges"], asg, r["n"], k, eps=0.05)
        rows.append(dict(method=method, seed=seed, setting=setting, graph=gi, family=r["family"], n=r["n"],
                         time_s=dt, mode="heuristic", beta=0.0, eps=eps_label, **m))

    for name in a.settings.split(","):
        recs = load_split(proc / f"{SETTINGS[name]}.pkl")
        for gi, r in enumerate(recs):
            for s in seeds:
                rng = np.random.default_rng(1000 * s + gi)
                t = time.perf_counter(); asg = random_balanced(r, k, rng); dt = time.perf_counter() - t
                add("random", s, name, gi, r, asg, dt)
                t = time.perf_counter(); asg = spectral(r, k, seed=s); dt = time.perf_counter() - t
                add("spectral", s, name, gi, r, asg, dt)
                t2 = time.perf_counter(); asg2 = repair(r, asg, k, eps); dt2 = dt + time.perf_counter() - t2
                add("spectral_repair", s, name, gi, r, asg2, dt2)
                t = time.perf_counter(); asg = kl_recursive(r, k, seed=s); dt = time.perf_counter() - t
                add("kl_bisect", s, name, gi, r, asg, dt)
            t = time.perf_counter(); asg = greedy_ldg(r, k, eps); dt = time.perf_counter() - t
            add("greedy", 0, name, gi, r, asg, dt)
            t = time.perf_counter(); asg = bfs_fill(r, k, eps); dt = time.perf_counter() - t
            add("bfs_fill", 0, name, gi, r, asg, dt)
            if name == "id":  # trade-off curve of the greedy heuristic for the Pareto figure
                for e in [0.1, 0.2, 0.5]:
                    t = time.perf_counter(); asg = greedy_ldg(r, k, e); dt = time.perf_counter() - t
                    add(f"greedy_eps{e:g}", 0, name, gi, r, asg, dt, eps_label=e)
        print("baselines done", name, flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "eval.csv", index=False)
    print(df.groupby(["setting", "method"])[["cut_ratio", "imbalance", "violation", "time_s"]].mean().round(4))


if __name__ == "__main__":
    main()
