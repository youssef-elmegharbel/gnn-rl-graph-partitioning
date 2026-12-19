"""Aggregate every results/runs/*/eval.csv into tables (results/tables) and figures (results/figures).
Everything is computed from the saved CSV/JSON files only."""
import argparse
import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

LABEL = {"random": "Random balanced", "greedy": "Greedy (LDG)", "bfs_fill": "BFS fill", "spectral": "Spectral (raw)",
         "spectral_repair": "Spectral + repair", "kl_bisect": "KL bisection (METIS stand-in)",
         "gnn_sup": "GNN, no RL (raw)", "gnn_sup_repair": "GNN, no RL + repair",
         "mlp_ppo": "MLP + PPO (RL, no GNN)", "gnn_ppo": "GNN + PPO (proposed)",
         "gnn_ppo_noctx": "GNN + PPO, no part context (ablation)"}
ORDER = list(LABEL)
COL = {"random": "#9e9e9e", "greedy": "#8d6e63", "bfs_fill": "#a1887f", "spectral": "#fb8c00",
       "spectral_repair": "#ffb74d", "kl_bisect": "#43a047", "gnn_sup": "#8e24aa", "gnn_sup_repair": "#ba68c8",
       "mlp_ppo": "#1e88e5", "gnn_ppo": "#e53935", "gnn_ppo_noctx": "#ef9a9a"}
FAMS = ["sbm", "ba", "rgg"]


def load(runs):
    dfs = []
    for f in glob.glob(str(Path(runs) / "*" / "eval.csv")):
        d = pd.read_csv(f)
        d["run"] = Path(f).parent.name
        dfs.append(d)
    return pd.concat(dfs, ignore_index=True)


def seed_stats(df, metric, by=("method", "setting")):
    """mean over graphs within seed -> mean/std/95% bootstrap CI over seeds."""
    per_seed = df.groupby(list(by) + ["seed"])[metric].mean().reset_index()
    rng = np.random.default_rng(0)
    rows = []
    for key, g in per_seed.groupby(list(by)):
        v = g[metric].values
        if len(v) > 1:
            bs = rng.choice(v, (5000, len(v))).mean(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
        else:
            lo = hi = v[0]
        key = key if isinstance(key, tuple) else (key,)
        rows.append(dict(zip(by, key), mean=v.mean(), std=v.std(ddof=1) if len(v) > 1 else np.nan,
                         ci_lo=lo, ci_hi=hi, n_seeds=len(v)))
    return pd.DataFrame(rows)


def fmt(m, s):
    return f"{m:.3f}" if np.isnan(s) else f"{m:.3f} ± {s:.3f}"


def md_table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--tables", default="results/tables")
    ap.add_argument("--figures", default="results/figures")
    a = ap.parse_args()
    T, Fg = Path(a.tables), Path(a.figures)
    T.mkdir(parents=True, exist_ok=True)
    Fg.mkdir(parents=True, exist_ok=True)
    df = load(a.runs)
    cons = df[df["mode"].isin(["constrained", "heuristic"]) & (df["beta"] == 0)]
    cons = cons[~cons["method"].str.contains("greedy_eps")]
    cons.to_csv(T / "all_constrained_per_graph.csv", index=False)

    # ---------- main table (in-distribution, constrained eps=0.05) ----------
    lines = ["# Results (all numbers computed from results/runs/*/eval.csv)\n"]
    for setting, title in [("id", "In-distribution test (n in 50-100; 50 graphs per family)"),
                           ("n200", "Unseen size n=200 (50 graphs per family)"),
                           ("n500", "Unseen size n=500 (50 graphs per family)")]:
        d = cons[cons["setting"] == setting]
        if d.empty:
            continue
        cs, im, vi = seed_stats(d, "cut_ratio"), seed_stats(d, "imbalance"), seed_stats(d, "violation")
        tm = d.groupby("method")["time_s"].mean()
        rows = []
        for m in ORDER:
            c = cs[cs["method"] == m]
            if c.empty:
                continue
            c = c.iloc[0]
            i_, v_ = im[im["method"] == m].iloc[0], vi[vi["method"] == m].iloc[0]
            rows.append({"Method": LABEL[m], "Cut ratio (mean ± std over seeds)": fmt(c["mean"], c["std"]),
                         "95% CI": f"[{c['ci_lo']:.3f}, {c['ci_hi']:.3f}]",
                         "Imbalance": fmt(i_["mean"], i_["std"]), "Violation rate": f"{v_['mean']:.3f}",
                         "Seeds": int(c["n_seeds"]), "Time/graph (s)": f"{tm[m]:.4f}"})
        tab = pd.DataFrame(rows)
        tab.to_csv(T / f"main_{setting}.csv", index=False)
        lines += [f"\n## {title}\n", md_table(tab), ""]
        # per-family breakdown
        fam_rows = []
        for m in ORDER:
            dm = d[d["method"] == m]
            if dm.empty:
                continue
            row = {"Method": LABEL[m]}
            for f in FAMS:
                s = seed_stats(dm[dm["family"] == f], "cut_ratio", by=("method",))
                row[f.upper()] = fmt(s["mean"].iloc[0], s["std"].iloc[0])
            fam_rows.append(row)
        ft = pd.DataFrame(fam_rows)
        ft.to_csv(T / f"family_{setting}.csv", index=False)
        lines += [f"\n### Cut ratio per graph family ({setting})\n", md_table(ft), ""]

    # ---------- paired Wilcoxon on per-graph cut ratio (seed-averaged), id setting ----------
    d = cons[cons["setting"] == "id"]
    pg = d.groupby(["method", "graph"])["cut_ratio"].mean().unstack(0)
    wrows = []
    for a_, b_ in [("gnn_ppo", "mlp_ppo"), ("gnn_ppo", "gnn_ppo_noctx"), ("gnn_ppo", "greedy"),
                   ("gnn_ppo", "gnn_sup_repair"), ("gnn_ppo", "kl_bisect"), ("mlp_ppo", "greedy")]:
        if a_ in pg and b_ in pg:
            x, y = pg[a_].values, pg[b_].values
            try:
                p = wilcoxon(x, y).pvalue
            except ValueError:
                p = float("nan")
            wrows.append({"A": LABEL[a_], "B": LABEL[b_], "mean cut A": f"{x.mean():.3f}", "mean cut B": f"{y.mean():.3f}",
                          "A better on # graphs": int((x < y).sum()), "of": len(x), "Wilcoxon p (no correction)": f"{p:.2g}"})
    if wrows:
        wt = pd.DataFrame(wrows)
        wt.to_csv(T / "wilcoxon_id.csv", index=False)
        lines += ["\n## Paired Wilcoxon signed-rank on per-graph cut ratio (seed-averaged, in-distribution)\n",
                  md_table(wt), "\nLower cut ratio is better. p-values are uncorrected.\n"]

    # ---------- reward-weight sensitivity (weighted mode) ----------
    wdf = df[df["mode"] == "weighted"]
    if not wdf.empty:
        wid = wdf[wdf["setting"] == "id"]
        cs, im = seed_stats(wid, "cut_ratio", by=("beta",)), seed_stats(wid, "imbalance", by=("beta",))
        rows = []
        for b in sorted(wid["beta"].unique()):
            c, i_ = cs[cs["beta"] == b].iloc[0], im[im["beta"] == b].iloc[0]
            rows.append({"beta": b, "Cut ratio": fmt(c["mean"], c["std"]), "Imbalance": fmt(i_["mean"], i_["std"]),
                         "Seeds": int(c["n_seeds"])})
        st = pd.DataFrame(rows)
        st.to_csv(T / "sensitivity_beta.csv", index=False)
        lines += ["\n## Reward-weight sensitivity (GNN+PPO, weighted mode, capacity slack 0.5, in-distribution test)\n",
                  md_table(st), ""]
        fig, ax = plt.subplots(figsize=(6.2, 4.4))
        base = df[(df["setting"] == "id") & df["method"].str.startswith("greedy_eps") | (df["method"] == "greedy") & (df["setting"] == "id")]
        gp = base.groupby("method")[["imbalance", "cut_ratio"]].mean().sort_values("imbalance")
        ax.plot(gp["imbalance"], gp["cut_ratio"], "s--", color=COL["greedy"], label="Greedy at slack 0.05/0.1/0.2/0.5")
        for m in ["spectral", "kl_bisect", "random"]:
            q = cons[(cons["setting"] == "id") & (cons["method"] == m)][["imbalance", "cut_ratio"]].mean()
            ax.scatter(q["imbalance"], q["cut_ratio"], s=60, color=COL[m], label=LABEL[m], zorder=3)
        for b in sorted(wid["beta"].unique()):
            g = wid[wid["beta"] == b].groupby("seed")[["imbalance", "cut_ratio"]].mean()
            ax.scatter(g["imbalance"], g["cut_ratio"], s=25, alpha=.5, color="#e53935")
            ax.scatter(g["imbalance"].mean(), g["cut_ratio"].mean(), s=110, marker="*", color="#b71c1c", zorder=4)
            ax.annotate(f"β={b:g}", (g["imbalance"].mean(), g["cut_ratio"].mean()), textcoords="offset points",
                        xytext=(6, 6), fontsize=9)
        ax.scatter([], [], s=110, marker="*", color="#b71c1c", label="GNN+PPO (mean over seeds; dots = seeds)")
        ax.set_xlabel("Imbalance (max load / mean load − 1)"); ax.set_ylabel("Cut ratio")
        ax.set_title("Cut-vs-balance trade-off (in-distribution test)"); ax.legend(fontsize=7); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(Fg / "fig_pareto.png", dpi=170); plt.close(fig)

    # ---------- figures: main bars per family ----------
    d = cons[cons["setting"] == "id"]
    meths = [m for m in ORDER if m in set(d["method"])]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    w = 0.8 / len(meths)
    for j, m in enumerate(meths):
        ys, es = [], []
        for f in FAMS:
            s = seed_stats(d[(d["method"] == m) & (d["family"] == f)], "cut_ratio", by=("method",))
            ys.append(s["mean"].iloc[0]); es.append(0 if np.isnan(s["std"].iloc[0]) else s["std"].iloc[0])
        ax.bar(np.arange(3) + j * w - 0.4 + w / 2, ys, w, yerr=es, color=COL[m], label=LABEL[m], capsize=2)
    ax.set_xticks(range(3)); ax.set_xticklabels(["SBM", "Barabási–Albert", "Random geometric"])
    ax.set_ylabel("Cut ratio (lower is better)"); ax.set_title("In-distribution test, k=4, capacity slack 0.05")
    ax.legend(fontsize=6.5, ncol=2); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(Fg / "fig_main_cut.png", dpi=170); plt.close(fig)

    # ---------- figure: robustness to unseen sizes ----------
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    xs = {"id": 75, "n200": 200, "n500": 500}
    for m in meths:
        pts = []
        for s_, x in xs.items():
            q = cons[(cons["setting"] == s_) & (cons["method"] == m)]
            if not q.empty:
                pts.append((x, q.groupby("seed")["cut_ratio"].mean().mean()))
        if pts:
            ax.plot(*zip(*pts), "o-", color=COL[m], label=LABEL[m], lw=2.2 if m == "gnn_ppo" else 1.2)
    ax.set_xscale("log"); ax.set_xticks([75, 200, 500]); ax.set_xticklabels(["50–100\n(train range)", "200", "500"])
    ax.set_ylabel("Cut ratio"); ax.set_title("Generalisation to unseen graph sizes"); ax.grid(alpha=.3)
    ax.legend(fontsize=6.5); fig.tight_layout(); fig.savefig(Fg / "fig_size_generalisation.png", dpi=170); plt.close(fig)

    # ---------- figure: learning curves ----------
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for m in ["gnn_ppo", "mlp_ppo", "gnn_ppo_noctx"]:
        curves = []
        for f in glob.glob(str(Path(a.runs) / f"{m}_constrained_s*" / "log.csv")):
            lg = pd.read_csv(f)
            lg = lg[lg["iter"] > 0]
            curves.append(lg.set_index("env_steps")["val_cut"])
        if curves:
            grid = np.linspace(min(c.index.min() for c in curves), max(c.index.max() for c in curves), 40)
            ys = np.array([np.interp(grid, c.index.values, c.values) for c in curves])
            ax.plot(grid, ys.mean(0), color=COL[m], label=f"{LABEL[m]} (n={len(curves)})")
            ax.fill_between(grid, ys.mean(0) - ys.std(0), ys.mean(0) + ys.std(0), color=COL[m], alpha=.2)
    g = cons[(cons["setting"] == "id") & (cons["method"] == "greedy")]["cut_ratio"].mean()
    ax.axhline(g, color=COL["greedy"], ls="--", label="Greedy (test)")
    ax.set_xlabel("Environment steps"); ax.set_ylabel("Validation cut ratio (greedy policy)")
    ax.set_title("PPO learning curves (mean ± std over seeds)"); ax.legend(fontsize=7); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(Fg / "fig_learning_curves.png", dpi=170); plt.close(fig)

    # ---------- runtime ----------
    sm = []
    for f in glob.glob(str(Path(a.runs) / "*" / "summary.json")):
        sm.append(json.load(open(f)))
    rt = cons.groupby(["method", "setting"])["time_s"].mean().unstack()
    rt = rt.reindex([m for m in ORDER if m in rt.index])
    rt_tab = rt.copy()
    rt_tab.index = [LABEL[m] for m in rt_tab.index]
    rt_tab.round(5).to_csv(T / "runtime_per_graph_seconds.csv")
    lines += ["\n## Inference time per graph in seconds (learned models: batch size 1, CPU, mean of 10 graphs; "
              "heuristics: mean over all test graphs and seeds)\n", md_table(rt_tab.round(4).reset_index().rename(columns={"index": "Method"})), ""]
    if sm:
        tr = pd.DataFrame([dict(run=s["tag"], method=s["method"], seed=s["seed"], mode=s["mode"], beta=s["beta"],
                                params=s["params"], env_steps=s["env_steps"], train_minutes=round(s["train_time_s"] / 60, 1))
                           for s in sm]).sort_values("run")
        tr.to_csv(T / "training_cost.csv", index=False)
        agg = tr[tr["mode"] == "constrained"].groupby("method").agg(params=("params", "first"), runs=("run", "count"),
                                                                      env_steps=("env_steps", "mean"),
                                                                      train_minutes=("train_minutes", "mean")).round(1)
        lines += ["\n## Training cost (constrained-mode runs; mean per run)\n", md_table(agg.reset_index()), ""]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    r = rt["id"] if "id" in rt else rt.iloc[:, 0]
    ax.barh([LABEL[m] for m in r.index], r.values, color=[COL[m] for m in r.index])
    ax.set_xscale("log"); ax.set_xlabel("seconds per graph (n in 50–100), log scale"); ax.invert_yaxis()
    ax.set_title("Inference time"); fig.tight_layout(); fig.savefig(Fg / "fig_runtime.png", dpi=170); plt.close(fig)

    (T / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", T / "RESULTS.md")


if __name__ == "__main__":
    main()
