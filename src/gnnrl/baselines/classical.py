"""Classical baselines: random balanced, LDG-style streaming greedy, spectral, KL recursive bisection
(METIS substitute: pymetis has no Python 3.14 wheel here), and a balance-repair routine."""
import networkx as nx
import numpy as np
from scipy.cluster.vq import kmeans2

from gnnrl.utils.metrics import cap_of


def dense_adj(rec):
    n = rec["n"]
    A = np.zeros((n, n))
    e = rec["edges"]
    if len(e):
        A[e[:, 0], e[:, 1]] = 1
        A[e[:, 1], e[:, 0]] = 1
    return A


def random_balanced(rec, k, rng):
    n = rec["n"]
    perm = rng.permutation(n)
    a = np.empty(n, dtype=np.int64)
    a[perm] = np.arange(n) % k
    return a


def greedy_ldg(rec, k, eps=0.05):
    """Streaming greedy in the same node order as the RL agent: maximise nbrs_in_part*(1-load/cap)."""
    n = rec["n"]
    A = dense_adj(rec)
    cap = cap_of(n, k, eps)
    a = -np.ones(n, dtype=np.int64)
    loads = np.zeros(k)
    for v in rec["order"]:
        nb = np.array([A[v][a == p].sum() for p in range(k)])
        score = nb * (1 - loads / cap)
        score[loads >= cap] = -1e9
        # tie-break towards the least-loaded part
        best = np.flatnonzero(score >= score.max() - 1e-12)
        p = best[np.argmin(loads[best])]
        a[v] = p
        loads[p] += 1
    return a


def spectral(rec, k, seed=0):
    n = rec["n"]
    A = dense_adj(rec)
    d = np.maximum(A.sum(1), 1)
    M = A / np.sqrt(d)[:, None] / np.sqrt(d)[None, :]
    w, V = np.linalg.eigh(M)
    U = V[:, -k:]
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-9)
    _, lab = kmeans2(U, k, minit="++", seed=seed, missing="warn")
    return lab.astype(np.int64)


def repair(rec, assign, k, eps=0.05):
    """Greedily move the cheapest nodes out of over-capacity parts until all loads <= cap."""
    n = rec["n"]
    A = dense_adj(rec)
    cap = cap_of(n, k, eps)
    a = assign.copy()
    loads = np.bincount(a, minlength=k).astype(int)
    guard = 0
    while loads.max() > cap and guard < 10 * n:
        guard += 1
        p = int(np.argmax(loads))
        nodes = np.flatnonzero(a == p)
        onehot = np.eye(k)[a]
        conn = A[nodes] @ onehot  # (m,k)
        gain = conn - conn[:, [p]]
        gain[:, loads >= cap] = -1e9
        gain[:, p] = -1e9
        i, q = np.unravel_index(np.argmax(gain), gain.shape)
        a[nodes[i]] = q
        loads[p] -= 1
        loads[q] += 1
    return a


def kl_recursive(rec, k, seed=0):
    """k-way partition by recursive Kernighan-Lin bisection (k must be a power of two)."""
    n = rec["n"]
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(map(tuple, rec["edges"]))
    a = np.zeros(n, dtype=np.int64)

    def rec_split(nodes, lo, kk, s):
        if kk == 1:
            a[list(nodes)] = lo
            return
        sub = G.subgraph(nodes)
        A_, B_ = nx.algorithms.community.kernighan_lin_bisection(sub, max_iter=10, seed=s)
        rec_split(A_, lo, kk // 2, s + 1)
        rec_split(B_, lo + kk // 2, kk // 2, s + 1)

    rec_split(list(range(n)), 0, k, seed)
    return a


def bfs_fill(rec, k, eps=0.05):
    """Follow the streaming (BFS) order and fill part 0, then part 1, ... up to the capacity."""
    n = rec["n"]
    cap = cap_of(n, k, eps)
    a = np.empty(n, dtype=np.int64)
    for i, v in enumerate(rec["order"]):
        a[v] = min(i // cap, k - 1)
    return a
