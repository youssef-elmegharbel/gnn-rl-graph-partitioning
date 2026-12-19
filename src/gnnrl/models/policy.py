"""Actor-critic with a GraphSAGE or per-node-MLP encoder, plus the supervised GNN baseline."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import DenseSAGEConv

from gnnrl.data.graphs import STATIC_DIM
from gnnrl.envs.partition_env import current_cut_ratio, obs_dim


class SAGEEncoder(nn.Module):
    def __init__(self, fin, H, L):
        super().__init__()
        self.inp = nn.Linear(fin, H)
        self.convs = nn.ModuleList([DenseSAGEConv(H, H) for _ in range(L)])

    def forward(self, X, A, valid):
        h = F.relu(self.inp(X))
        for c in self.convs:
            h = h + F.relu(c(h, A, valid))
        return h * valid.unsqueeze(-1).float()


class MLPEncoder(nn.Module):
    def __init__(self, fin, H, L):
        super().__init__()
        self.inp = nn.Linear(fin, H)
        self.lins = nn.ModuleList([nn.Linear(H, H) for _ in range(L)])

    def forward(self, X, A, valid):
        h = F.relu(self.inp(X))
        for l in self.lins:
            h = h + F.relu(l(h))
        return h * valid.unsqueeze(-1).float()


class ActorCritic(nn.Module):
    """encoder: 'gnn' | 'mlp'. use_ctx=False removes the per-part context from the policy head."""

    def __init__(self, k, encoder="gnn", hidden=64, layers=2, use_ctx=True, skip_init=(6.0, -3.0), interact=False):
        super().__init__()
        self.k, self.use_ctx, self.interact = k, use_ctx, interact
        fin = obs_dim(STATIC_DIM, k)
        self.enc = (SAGEEncoder if encoder == "gnn" else MLPEncoder)(fin, hidden, layers)
        if use_ctx:
            self.head = nn.Sequential(nn.Linear((3 if interact else 2) * hidden + 3, hidden), nn.ReLU(), nn.Linear(hidden, 1))
            # linear skip over [neighbour affinity, relative load]; initialised to a greedy-like prior
            self.skip = nn.Parameter(torch.tensor([skip_init[0], skip_init[1]]))
        else:
            self.head = nn.Linear(hidden, k)
        self.critic = nn.Sequential(nn.Linear(hidden + 3, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, b, X, onehot, nb, loads, cur, t, cap):
        B = b.B
        ar = torch.arange(B, device=X.device)
        h = self.enc(X, b.A, b.valid)
        hc = h[ar, cur]
        k = self.k
        if self.use_ctx:
            cnt = onehot.sum(1)
            pm = torch.bmm(onehot.transpose(1, 2), h) / cnt.clamp(min=1).unsqueeze(-1)
            nbc = nb[ar, cur] / b.deg[ar, cur].clamp(min=1).unsqueeze(-1)
            ctx = torch.cat([pm, (loads / cap.unsqueeze(1)).unsqueeze(-1), nbc.unsqueeze(-1),
                             (cnt > 0).float().unsqueeze(-1)], -1)
            hce = hc.unsqueeze(1).expand(-1, k, -1)
            parts = [hce, ctx] + ([hce * pm] if self.interact else [])
            logits = self.head(torch.cat(parts, -1)).squeeze(-1)
            logits = logits + self.skip[0] * nbc + self.skip[1] * (loads / cap.unsqueeze(1))
        else:
            logits = self.head(hc)
        pooled = (h * b.valid.unsqueeze(-1).float()).sum(1) / b.n.float().unsqueeze(-1)
        t_t = t if torch.is_tensor(t) else torch.full((B,), float(t), device=X.device)
        glob = torch.stack([t_t.float() / b.n.float(),
                            loads.max(1).values / (b.n.float() / k),
                            current_cut_ratio(b, onehot, nb)], -1)
        value = self.critic(torch.cat([pooled, glob], -1)).squeeze(-1)
        return logits, value


class GNNSup(nn.Module):
    """GNN without RL: static features -> soft assignment, trained with normalised-cut + balance loss."""

    def __init__(self, k, hidden=64, layers=2):
        super().__init__()
        self.k = k
        self.inp = nn.Linear(STATIC_DIM, hidden)
        self.convs = nn.ModuleList([DenseSAGEConv(hidden, hidden) for _ in range(layers)])
        self.out = nn.Linear(hidden, k)

    def forward(self, b):
        h = F.relu(self.inp(b.S))
        for c in self.convs:
            h = h + F.relu(c(h, b.A, b.valid))
        return self.out(h)  # (B,N,k) logits

    def loss(self, b, lam):
        P = torch.softmax(self(b), -1) * b.valid.unsqueeze(-1).float()
        PP = torch.bmm(P, P.transpose(1, 2))
        cut = ((b.A * (1 - PP)).sum((1, 2)) / 2.0) / b.W.clamp(min=1)
        load = P.sum(1) / (b.n.float() / self.k).unsqueeze(-1)
        bal = ((load - 1) ** 2).mean(-1)
        return (cut + lam * bal).mean(), cut.mean(), bal.mean()
