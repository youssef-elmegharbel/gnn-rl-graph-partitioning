"""Run every experiment of the study with a small process pool (resumable: finished runs are skipped).

  python scripts/run_all.py --workers 3 --threads 2
Jobs: 5 seeds x {gnn_ppo, mlp_ppo, gnn_ppo_noctx, gnn_sup} (constrained mode) and the reward-weight
sensitivity (gnn_ppo, weighted mode, beta in {0,1,5}, 3 seeds). Baselines: scripts/run_baselines.py.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gnnrl.utils.common import load_cfg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--only", default="", help="comma list of methods to run (default all)")
    ap.add_argument("--no-sensitivity", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=1e9, help="per-run wall-clock cap passed to train.py")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    jobs = []
    for s in cfg["seeds"]:
        for m in ["gnn_ppo", "mlp_ppo"]:
            jobs.append((f"{m}_constrained_s{s}", ["--method", m, "--seed", str(s)]))
    for s in cfg["seeds"]:
        jobs.append((f"gnn_sup_constrained_s{s}", ["--method", "gnn_sup", "--seed", str(s)]))
    for s in cfg["seeds"]:
        jobs.append((f"gnn_ppo_noctx_constrained_s{s}", ["--method", "gnn_ppo_noctx", "--seed", str(s)]))
    if not a.no_sensitivity:
        sc = cfg["sensitivity"]
        for b in sc["betas"]:
            for s in sc["seeds"]:
                jobs.append((f"gnn_ppo_weighted_b{b:g}_s{s}",
                             ["--method", "gnn_ppo", "--seed", str(s), "--mode", "weighted", "--beta", str(b),
                              "--steps", str(sc["total_steps"])]))
    only = [x for x in a.only.split(",") if x]
    if only:
        jobs = [j for j in jobs if any(j[0].startswith(o) for o in only)]
    todo = [j for j in jobs if not (Path("results/runs") / j[0] / "summary.json").exists()]
    print(f"{len(jobs)} jobs, {len(todo)} to run", flush=True)
    Path("results/logs").mkdir(parents=True, exist_ok=True)
    running = []
    while todo or running:
        running = [(n, p) for n, p in running if p.poll() is None]
        while todo and len(running) < a.workers:
            name, args = todo.pop(0)
            log = open(f"results/logs/{name}.log", "w")
            cmd = [sys.executable, "scripts/train.py", "--config", a.config, "--threads", str(a.threads),
                   "--max-minutes", str(a.max_minutes)] + args
            running.append((name, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)))
            print(time.strftime("%H:%M:%S"), "started", name, flush=True)
        time.sleep(5)
    print("all jobs finished", flush=True)


if __name__ == "__main__":
    main()
