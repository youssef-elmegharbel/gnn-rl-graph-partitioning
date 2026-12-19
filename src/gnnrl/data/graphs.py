"""Synthetic graph families, static node features and batching."""
import math
import pickle
from pathlib import Path

import networkx as nx
import numpy as np
import torch

FAMILIES = ["sbm", "ba", "rgg"]
K_PARTS = 4
N_EIG = 4
STATIC_DIM = 3 + N_EIG  # log1p(deg), deg/mean_deg, clustering, Laplacian PE


def _connected(G):
    return G.number_of_nodes() > 0 and nx.is_connected(G)


def gen_graph(family: str, n: int, rng: np.random.Generator) -> nx.Graph:
    """Generate one connected graph of the given family (largest component if retries fail)."""
    G = None
    for _ in range(30):
        seed = int(rng.integers(2**31 - 1))
        if family == "sbm":
            k = K_PARTS
            base = [n // k + (1 if i < n % k else 0) for i in range(k)]
            avg_deg = rng.uniform(6, 12)
            ratio = rng.uniform(0.05, 0.25)
            s = n / k
            p_in = min(0.95, avg_deg / ((s - 1) + ratio * (n - s)))
            p_out = ratio * p_in
            P = [[p_in if i == j else p_out for j in range(k)] for i in range(k)]
            G = nx.stochastic_block_model(base, P, seed=seed)
        elif family == "ba":
            m = int(rng.integers(2, 5))
            G = nx.barabasi_albert_graph(n, m, seed=seed)
        elif family == "rgg":
            avg_deg = rng.uniform(6, 10) * 1.35  # boundary effect lowers realised degree
            r = math.sqrt(avg_deg / (math.pi * n))
            G = nx.random_geometric_graph(n, r, seed=seed)
        else:
            raise ValueError(family)
        G = nx.Graph(G)
        G.remove_edges_from(nx.selfloop_edges(G))
        if _connected(G):
            break
    if not _connected(G):
        comp = max(nx.connected_components(G), key=len)
        G = G.subgraph(comp).copy()
    return nx.convert_node_labels_to_integers(G)


def static_features(G: nx.Graph) -> np.ndarray:
    n = G.number_of_nodes()
    A = nx.to_numpy_array(G, nodelist=range(n))
    deg = A.sum(1)
    clus = np.array([nx.clustering(G, i) for i in range(n)])
    dinv = 1.0 / np.sqrt(np.maximum(deg, 1))
    L = np.eye(n) - dinv[:, None] * A * dinv[None, :]
    w, V = np.linalg.eigh(L)
    pe = V[:, 1:1 + N_EIG] * math.sqrt(n)
    if pe.shape[1] < N_EIG:
        pe = np.pad(pe, ((0, 0), (0, N_EIG - pe.shape[1])))
    for j in range(pe.shape[1]):  # sign normalisation
        if pe[np.argmax(np.abs(pe[:, j])), j] < 0:
            pe[:, j] = -pe[:, j]
    f = np.concatenate([np.log1p(deg)[:, None], (deg / max(deg.mean(), 1e-9))[:, None],
                        clus[:, None], pe], 1)
    return f.astype(np.float32)


def bfs_order(G, deg):
    """Streaming order: BFS from the highest-degree node, visiting higher-degree neighbours first."""
    start = int(np.argmax(deg))
    seen, order, queue = {start}, [start], [start]
    qi = 0
    while qi < len(queue):
        v = queue[qi]
        qi += 1
        for u in sorted(G.neighbors(v), key=lambda x: (-deg[x], x)):
            if u not in seen:
                seen.add(u)
                order.append(u)
                queue.append(u)
    assert len(order) == len(deg), "graph must be connected"
    return np.array(order, dtype=np.int64)


def make_record(G: nx.Graph, family: str) -> dict:
    n = G.number_of_nodes()
    edges = np.array(list(G.edges()), dtype=np.int32).reshape(-1, 2)
    deg = np.array([G.degree(i) for i in range(n)])
    order = bfs_order(G, deg)
    return dict(family=family, n=n, edges=edges, order=order, static=static_features(G))


def make_split(per_family: int, n_range, seed: int):
    rng = np.random.default_rng(seed)
    out = []
    for fam in FAMILIES:
        for _ in range(per_family):
            n = int(rng.integers(n_range[0], n_range[1] + 1))
            out.append(make_record(gen_graph(fam, n, rng), fam))
    return out


def save_split(recs, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(recs, f)


def load_split(path):
    with open(path, "rb") as f:
        return pickle.load(f)


class Batch:
    """Padded dense batch of graphs (unit node weights, unit edge weights)."""

    def __init__(self, recs, device):
        B = len(recs)
        N = max(r["n"] for r in recs)
        A = np.zeros((B, N, N), np.float32)
        S = np.zeros((B, N, STATIC_DIM), np.float32)
        order = np.zeros((B, N), np.int64)
        for i, r in enumerate(recs):
            e = r["edges"]
            if len(e):
                A[i, e[:, 0], e[:, 1]] = 1.0
                A[i, e[:, 1], e[:, 0]] = 1.0
            S[i, :r["n"]] = r["static"]
            order[i, :r["n"]] = r["order"]
        n = np.array([r["n"] for r in recs])
        self.recs = recs
        self.device = device
        self.B, self.N = B, N
        self.A = torch.from_numpy(A).to(device)
        self.S = torch.from_numpy(S).to(device)
        self.order = torch.from_numpy(order).to(device)
        self.n = torch.from_numpy(n).to(device)
        self.valid = (torch.arange(N, device=device)[None, :] < self.n[:, None])
        self.deg = self.A.sum(-1)
        self.W = self.A.sum((1, 2)) / 2.0

    def cap(self, k, eps):
        nf = self.n.float()
        return torch.maximum(torch.ceil(nf / k), torch.floor((1 + eps) * nf / k))

    def index(self, idx):
        b = object.__new__(Batch)
        b.recs = None
        b.device, b.B, b.N = self.device, len(idx), self.N
        for name in ["A", "S", "order", "n", "valid", "deg", "W"]:
            setattr(b, name, getattr(self, name)[idx])
        return b
