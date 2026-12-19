import numpy as np


def cap_of(n, k, eps):
    return max(int(np.ceil(n / k)), int(np.floor((1 + eps) * n / k)))


def partition_metrics(edges, assign, n, k, eps=0.05):
    """cut ratio, imbalance (max load / mean load - 1), violation of the eps-capacity (0/1)."""
    assign = np.asarray(assign)[:n]
    m = len(edges)
    cut = int((assign[edges[:, 0]] != assign[edges[:, 1]]).sum()) if m else 0
    loads = np.bincount(assign, minlength=k)
    return dict(cut_ratio=cut / max(m, 1), imbalance=float(loads.max() / (n / k) - 1.0),
                violation=int(loads.max() > cap_of(n, k, eps)))
