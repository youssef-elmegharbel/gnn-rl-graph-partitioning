"""Batched sequential graph-partitioning environment (torch, padded dense graphs).

Nodes arrive in a fixed order (highest degree first); the action assigns the current node to one of
k parts. Reward at each step = -scale * (newly cut edge weight / total edge weight
                                      + beta * increase of (max part load / ideal load)).
The action mask removes any part whose load already equals the cap.
"""
import torch
import torch.nn.functional as F

REWARD_SCALE = 10.0


def obs_from_assign(b, assign, cur, k):
    """assign: (B,N) long (-1 = unassigned / padding); cur: (B,) current node index."""
    B, N = assign.shape
    asg = (assign >= 0)
    onehot = F.one_hot(assign.clamp(min=0), k).float() * asg.unsqueeze(-1).float()
    nb = torch.bmm(b.A, onehot)  # (B,N,k) weight of already-assigned neighbours per part
    nbfrac = nb / b.deg.clamp(min=1).unsqueeze(-1)
    curflag = F.one_hot(cur, N).float().unsqueeze(-1)
    X = torch.cat([b.S, asg.unsqueeze(-1).float(), onehot, nbfrac, curflag], -1)
    X = X * b.valid.unsqueeze(-1).float()
    loads = onehot.sum(1)
    return X, onehot, nb, loads


def obs_dim(static_dim, k):
    return static_dim + 1 + k + k + 1


def current_cut_ratio(b, onehot, nb):
    asg = onehot.sum(-1)
    same = (nb * onehot).sum(-1)
    cut = ((nb.sum(-1) - same) * asg).sum(1) / 2.0
    return cut / b.W.clamp(min=1)


def step_reward(b, nb, loads, cur, a, k, beta):
    ar = torch.arange(b.B, device=nb.device)
    nb_cur = nb[ar, cur]  # (B,k)
    dcut = (nb_cur.sum(-1) - nb_cur[ar, a]) / b.W.clamp(min=1)
    ideal = b.n.float() / k
    new_loads = loads.clone()
    new_loads[ar, a] += 1
    dM = (new_loads.max(1).values - loads.max(1).values) / ideal
    return -REWARD_SCALE * (dcut + beta * dM)


def action_mask(loads, cap):
    mask = loads < cap.unsqueeze(1)
    none = ~mask.any(1, keepdim=True)
    return mask | none


@torch.no_grad()
def rollout(model, b, k, eps, beta, sample, store=False):
    """Run one episode per graph in the batch (all in lockstep). Returns final assignment and,
    optionally, the per-step buffers needed for PPO."""
    dev = b.device
    B, N = b.B, b.N
    cap = b.cap(k, eps)
    assign = torch.full((B, N), -1, dtype=torch.long, device=dev)
    ar = torch.arange(B, device=dev)
    T = int(b.n.max())
    buf = dict(snap=[], cur=[], act=[], logp=[], val=[], rew=[], active=[]) if store else None
    for t in range(T):
        active = t < b.n
        cur = b.order[:, t]
        X, onehot, nb, loads = obs_from_assign(b, assign, cur, k)
        logits, value = model(b, X, onehot, nb, loads, cur, t, cap)
        mask = action_mask(loads, cap)
        logits = logits.masked_fill(~mask, -1e9)
        if sample:
            a = torch.distributions.Categorical(logits=logits).sample()
        else:
            a = logits.argmax(-1)
        if store:
            logp = torch.log_softmax(logits, -1)[ar, a]
            r = step_reward(b, nb, loads, cur, a, k, beta) * active.float()
            buf["snap"].append(assign.clone().to(torch.int8))
            buf["cur"].append(cur)
            buf["act"].append(a)
            buf["logp"].append(logp)
            buf["val"].append(value)
            buf["rew"].append(r)
            buf["active"].append(active)
        idx = ar[active]
        assign[idx, cur[active]] = a[active]
    if store:
        buf = {kk: torch.stack(v) for kk, v in buf.items()}  # (T,B,...)
    return assign, buf
