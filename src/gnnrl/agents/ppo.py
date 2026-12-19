"""Masked PPO with GAE for the batched partition environment."""
import time

import numpy as np
import torch

from gnnrl.data.graphs import Batch
from gnnrl.envs.partition_env import action_mask, obs_from_assign, rollout
from gnnrl.utils.metrics import partition_metrics


def collect(model, recs, k, eps, beta):
    dev = next(model.parameters()).device
    b = Batch(recs, dev)
    assign, buf = rollout(model, b, k, eps, beta, sample=True, store=True)
    return b, buf


def gae(buf, gamma, lam):
    r, v, act = buf["rew"], buf["val"], buf["active"]
    T, B = r.shape
    adv = torch.zeros_like(r)
    last = torch.zeros(B, device=r.device)
    for t in reversed(range(T)):
        has_next = act[t + 1] if t + 1 < T else torch.zeros(B, dtype=torch.bool, device=r.device)
        nv = torch.where(has_next, v[t + 1] if t + 1 < T else torch.zeros_like(v[0]), torch.zeros_like(v[0]))
        delta = r[t] + gamma * nv - v[t]
        last = delta + gamma * lam * has_next.float() * last
        adv[t] = last * act[t].float()
    ret = adv + v
    return adv, ret


def group_advantage(buf, group):
    """POMO/GRPO-style baseline: consecutive blocks of `group` envs are copies of one graph; the advantage of
    a step is its undiscounted return-to-go minus the mean return-to-go of the copies at the same step."""
    r, act = buf["rew"], buf["active"]
    T, B = r.shape
    rtg = torch.flip(torch.cumsum(torch.flip(r, [0]), 0), [0])
    g = rtg.view(T, B // group, group)
    adv = (g - g.mean(-1, keepdim=True)).view(T, B) * act.float()
    return adv, rtg


def ppo_update(model, opt, b, buf, k, eps, cfg, rng):
    if cfg.get("group", 1) > 1:
        adv, ret = group_advantage(buf, cfg["group"])
    else:
        adv, ret = gae(buf, cfg["gamma"], cfg["gae_lambda"])
    act = buf["active"]
    ti, ei = act.nonzero(as_tuple=True)  # sample (t, env)
    S = len(ti)
    snap = buf["snap"][ti, ei].long()
    cur, a_old, lp_old = buf["cur"][ti, ei], buf["act"][ti, ei], buf["logp"][ti, ei]
    adv_f, ret_f = adv[ti, ei], ret[ti, ei]
    adv_f = (adv_f - adv_f.mean()) / (adv_f.std() + 1e-8)
    cap_all = b.cap(k, eps)
    stats = dict(pl=0., vl=0., ent=0., n=0)
    for _ in range(cfg["epochs"]):
        perm = torch.from_numpy(rng.permutation(S)).to(snap.device)
        for s in range(0, S, cfg["minibatch"]):
            mb = perm[s:s + cfg["minibatch"]]
            sb = b.index(ei[mb])
            X, onehot, nb, loads = obs_from_assign(sb, snap[mb], cur[mb], k)
            logits, value = model(sb, X, onehot, nb, loads, cur[mb], ti[mb].float(), cap_all[ei[mb]])
            mask = action_mask(loads, cap_all[ei[mb]])
            logits = logits.masked_fill(~mask, -1e9)
            logp_all = torch.log_softmax(logits, -1)
            lp = logp_all.gather(1, a_old[mb].unsqueeze(1)).squeeze(1)
            ratio = torch.exp(lp - lp_old[mb])
            a_mb = adv_f[mb]
            pl = -torch.min(ratio * a_mb, torch.clamp(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * a_mb).mean()
            vl = 0.5 * ((value - ret_f[mb]) ** 2).mean()
            p = logp_all.exp()
            ent = -(p * logp_all.masked_fill(~mask, 0.0)).sum(-1).mean()
            loss = pl + cfg["vf_coef"] * vl - cfg["ent_coef"] * ent
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
            opt.step()
            stats["pl"] += pl.item(); stats["vl"] += vl.item(); stats["ent"] += ent.item(); stats["n"] += 1
    n = max(stats["n"], 1)
    return dict(policy_loss=stats["pl"] / n, value_loss=stats["vl"] / n, entropy=stats["ent"] / n)


@torch.no_grad()
def evaluate_policy(model, recs, k, eps, beta, chunk=25):
    """Greedy rollout of the policy on all graphs; returns list of metric dicts."""
    model.eval()
    dev = next(model.parameters()).device
    rows = []
    for s in range(0, len(recs), chunk):
        part = recs[s:s + chunk]
        b = Batch(part, dev)
        assign, _ = rollout(model, b, k, eps, beta, sample=False)
        assign = assign.cpu().numpy()
        for i, r in enumerate(part):
            m = partition_metrics(r["edges"], assign[i], r["n"], k, eps=0.05)
            m.update(family=r["family"], n=r["n"], assign=assign[i, :r["n"]].copy())
            rows.append(m)
    model.train()
    return rows


@torch.no_grad()
def time_policy_b1(model, recs, k, eps, beta, n_graphs=10):
    """Mean wall-clock seconds per graph when graphs are processed one at a time."""
    import time as _t
    model.eval()
    dev = next(model.parameters()).device
    sub = recs[:: max(1, len(recs) // n_graphs)][:n_graphs]
    bs = [Batch([r], dev) for r in sub]
    t0 = _t.perf_counter()
    for b in bs:
        rollout(model, b, k, eps, beta, sample=False)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = (_t.perf_counter() - t0) / len(bs)
    model.train()
    return dt
