"""Train one model (one seed) and evaluate it on all test settings.

methods: gnn_ppo | mlp_ppo | gnn_ppo_noctx | gnn_sup
modes:   constrained (action mask, eps=cfg eps, beta=0) | weighted (eps=0.5, reward penalises imbalance by beta)
Outputs go to results/runs/<tag>/ (log.csv, eval.csv, summary.json); checkpoint to checkpoints/<tag>.pt
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gnnrl.agents.ppo import collect, evaluate_policy, ppo_update, time_policy_b1  # noqa: E402
from gnnrl.baselines.classical import repair  # noqa: E402
from gnnrl.data.graphs import Batch, load_split  # noqa: E402
from gnnrl.envs import partition_env as penv  # noqa: E402
from gnnrl.models.policy import ActorCritic, GNNSup  # noqa: E402
from gnnrl.utils.common import load_cfg, set_seed, write_json  # noqa: E402
from gnnrl.utils.metrics import partition_metrics  # noqa: E402

SETTINGS = {"id": "test_id", "n200": "test_200", "n500": "test_500"}


def eval_sup(model, recs, k, chunk=25, do_repair=False):
    model.eval()
    dev = next(model.parameters()).device
    rows = []
    with torch.no_grad():
        for s in range(0, len(recs), chunk):
            part = recs[s:s + chunk]
            b = Batch(part, dev)
            a = model(b).argmax(-1).cpu().numpy()
            for i, r in enumerate(part):
                asg = a[i, :r["n"]]
                if do_repair:
                    asg = repair(r, asg, k)
                m = partition_metrics(r["edges"], asg, r["n"], k)
                m.update(family=r["family"], n=r["n"])
                rows.append(m)
    model.train()
    return rows


def time_sup_b1(model, recs, k, n_graphs=10, do_repair=False):
    model.eval()
    dev = next(model.parameters()).device
    sub = recs[:: max(1, len(recs) // n_graphs)][:n_graphs]
    t0 = time.perf_counter()
    with torch.no_grad():
        for r in sub:
            b = Batch([r], dev)
            a = model(b).argmax(-1).cpu().numpy()[0, :r["n"]]
            if do_repair:
                repair(r, a, k)
    dt = (time.perf_counter() - t0) / len(sub)
    model.train()
    return dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--method", required=True, choices=["gnn_ppo", "mlp_ppo", "gnn_ppo_noctx", "gnn_sup"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="constrained", choices=["constrained", "weighted"])
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-minutes", type=float, default=1e9)
    ap.add_argument("--out", default="results/runs")
    ap.add_argument("--train-graphs", type=int, default=None, help="smoke tests only")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. ppo.ent_coef=0.05 reward_scale=1")
    ap.add_argument("--no-eval-big", action="store_true", help="skip n=200/500 (smoke tests)")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    for kv in a.set:
        key, val = kv.split("=")
        d = cfg
        parts = key.split(".")
        for pk in parts[:-1]:
            d = d[pk]
        d[parts[-1]] = yaml.safe_load(val)
    penv.REWARD_SCALE = float(cfg.get("reward_scale", 10.0))
    k = cfg["k"]
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is False")
    set_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    eps = cfg["eps"] if a.mode == "constrained" else cfg["sensitivity"]["eps"]
    beta = 0.0 if a.mode == "constrained" else a.beta
    tag = f"{a.method}_{a.mode}" + (f"_b{a.beta:g}" if a.mode == "weighted" else "") + f"_s{a.seed}"
    out = Path(a.out) / tag
    out.mkdir(parents=True, exist_ok=True)
    proc = Path(cfg["data"]["processed"])
    train, val = load_split(proc / "train.pkl"), load_split(proc / "val.pkl")
    if a.train_graphs:
        train = train[:: max(1, len(train) // a.train_graphs)][: a.train_graphs]
    pc = cfg["ppo"]
    total = a.steps or pc["total_steps"]
    log, t0, best_state, best_score = [], time.perf_counter(), None, float("inf")
    if a.method == "gnn_sup":
        model = GNNSup(k, cfg["model"]["hidden"], cfg["model"]["layers"]).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=cfg["sup"]["lr"])
        sc = cfg["sup"]
        n_steps = a.steps or sc["steps"]
        for it in range(1, n_steps + 1):
            idx = rng.integers(0, len(train), sc["batch"])
            b = Batch([train[i] for i in idx], dev)
            loss, cut, bal = model.loss(b, sc["balance_weight"])
            opt.zero_grad(); loss.backward(); opt.step()
            if it % 250 == 0 or it == n_steps:
                rows = eval_sup(model, val, k)
                v = float(np.mean([r["cut_ratio"] for r in rows]))
                log.append(dict(iter=it, loss=loss.item(), soft_cut=cut.item(), soft_bal=bal.item(),
                                val_cut=v, val_imb=float(np.mean([r["imbalance"] for r in rows])),
                                val_viol=float(np.mean([r["violation"] for r in rows])),
                                time_s=time.perf_counter() - t0))
                print(tag, log[-1], flush=True)
        train_time = time.perf_counter() - t0
        env_steps = 0
    else:
        enc = "mlp" if a.method == "mlp_ppo" else "gnn"
        model = ActorCritic(k, enc, cfg["model"]["hidden"], cfg["model"]["layers"],
                            use_ctx=(a.method != "gnn_ppo_noctx"),
                            interact=bool(cfg["model"].get("interact", False))).to(dev)
        skip = [p_ for n_, p_ in model.named_parameters() if n_ == "skip"]
        rest = [p_ for n_, p_ in model.named_parameters() if n_ != "skip"]
        groups = [dict(params=rest, lr=pc["lr"])] + ([dict(params=skip, lr=pc["skip_lr"])] if skip else [])
        opt = torch.optim.Adam(groups)
        steps, it = 0, 0
        rows0 = evaluate_policy(model, val, k, eps, beta)  # untrained prior, logged but never selected
        log.append(dict(iter=0, env_steps=0, val_cut=float(np.mean([r["cut_ratio"] for r in rows0])),
                        val_imb=float(np.mean([r["imbalance"] for r in rows0])),
                        val_viol=float(np.mean([r["violation"] for r in rows0])), time_s=0.0))
        print(tag, "untrained prior", log[-1], flush=True)
        while steps < total and (time.perf_counter() - t0) / 60 < a.max_minutes:
            grp = pc.get("group", 1)
            idx = np.repeat(rng.integers(0, len(train), pc["envs_per_iter"] // grp), grp)
            b, buf = collect(model, [train[i] for i in idx], k, eps, beta)
            steps += int(b.n.sum())
            ep_ret = buf["rew"].sum(0).mean().item()
            st = ppo_update(model, opt, b, buf, k, eps, pc, rng)
            it += 1
            last = steps >= total
            if it % pc["eval_every"] == 0 or last or it == 1:
                rows = evaluate_policy(model, val, k, eps, beta)
                vc = float(np.mean([r["cut_ratio"] for r in rows]))
                vi = float(np.mean([r["imbalance"] for r in rows]))
                score = vc + beta * vi
                if score < best_score:
                    best_score = score
                    best_state = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
                log.append(dict(iter=it, env_steps=steps, train_return=ep_ret, val_cut=vc, val_imb=vi,
                                val_viol=float(np.mean([r["violation"] for r in rows])), **st,
                                time_s=time.perf_counter() - t0))
                print(tag, {kk: round(v, 4) for kk, v in log[-1].items()}, flush=True)
        train_time = time.perf_counter() - t0
        env_steps = steps
        model.load_state_dict(best_state)
    pd.DataFrame(log).to_csv(out / "log.csv", index=False)
    Path("checkpoints").mkdir(exist_ok=True)
    torch.save(model.state_dict(), f"checkpoints/{tag}.pt")

    # ---- final evaluation on the held-out test settings (greedy / argmax policies) ----
    all_rows, times = [], {}
    settings = {"id": SETTINGS["id"]} if a.no_eval_big else SETTINGS
    for name, f in settings.items():
        recs = load_split(proc / f"{f}.pkl")
        if a.method == "gnn_sup":
            for variant, rep in [("gnn_sup", False), ("gnn_sup_repair", True)]:
                rows = eval_sup(model, recs, k, do_repair=rep)
                tm = time_sup_b1(model, recs, k, do_repair=rep)
                times[f"{variant}/{name}"] = tm
                for gi, r in enumerate(rows):
                    all_rows.append(dict(method=variant, seed=a.seed, setting=name, graph=gi, time_s=tm, **r))
        else:
            rows = evaluate_policy(model, recs, k, eps, beta)
            tm = time_policy_b1(model, recs, k, eps, beta)
            times[f"{a.method}/{name}"] = tm
            for gi, r in enumerate(rows):
                r = {kk: v for kk, v in r.items() if kk != "assign"}
                all_rows.append(dict(method=a.method, seed=a.seed, setting=name, graph=gi, time_s=tm, **r))
    df = pd.DataFrame(all_rows)
    df["mode"], df["beta"], df["eps"] = a.mode, beta, eps
    df.to_csv(out / "eval.csv", index=False)
    write_json(dict(tag=tag, method=a.method, seed=a.seed, mode=a.mode, beta=beta, eps=eps, device=a.device,
                    params=sum(p.numel() for p in model.parameters()), env_steps=env_steps,
                    train_time_s=train_time, time_per_graph_b1=times, best_val_score=best_score,
                    torch=torch.__version__), out / "summary.json")
    print("DONE", tag, f"train_time={train_time:.0f}s", flush=True)


if __name__ == "__main__":
    main()
