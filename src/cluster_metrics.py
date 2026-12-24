"""Phase 6. Internal indices (no labels) and external indices (against true labels)."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def _codes(a):
    return np.unique(np.asarray(a), return_inverse=True)[1]


def davies_bouldin(X, lab):
    """DB = (1/K) Σ_i max_{j≠i} (s_i + s_j) / d(w_i, w_j). Lower is better."""
    lab = _codes(lab)
    K = lab.max() + 1
    W = np.array([X[lab == k].mean(0) for k in range(K)])
    s = np.array([np.linalg.norm(X[lab == k] - W[k], axis=1).mean() for k in range(K)])
    d = np.linalg.norm(W[:, None] - W[None], axis=2)
    np.fill_diagonal(d, np.inf)
    return float(((s[:, None] + s[None]) / d).max(1).mean())


def dunn(X, lab):
    """Dunn = smallest distance between clusters / largest diameter. Higher is better. O(n²)."""
    lab = _codes(lab)
    sq = (X ** 2).sum(1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * X @ X.T, 0))
    same = lab[:, None] == lab[None]
    if same.all():
        return float("nan")
    diam = D[same].max()
    return float(D[~same].min() / diam) if diam > 0 else float("inf")


def contingency(y, lab):
    y, lab = _codes(y), _codes(lab)
    M = np.zeros((y.max() + 1, lab.max() + 1), int)
    np.add.at(M, (y, lab), 1)
    return M


def accuracy(y, lab):
    """Match each cluster to at most one label to maximise hits (Hungarian algorithm)."""
    M = contingency(y, lab)
    r, c = linear_sum_assignment(-M)
    return float(M[r, c].sum() / M.sum())


def mutual_information(y, lab):
    P = contingency(y, lab) / len(np.asarray(y))
    Q = P.sum(1, keepdims=True) @ P.sum(0, keepdims=True)
    nz = P > 0
    return float((P[nz] * np.log(P[nz] / Q[nz])).sum())


def _entropy(a):
    p = np.bincount(_codes(a)) / len(np.asarray(a))
    return float(-(p * np.log(p)).sum())


def nmi(y, lab):
    """MI / arithmetic mean of the two entropies."""
    h = (_entropy(y) + _entropy(lab)) / 2
    return mutual_information(y, lab) / h if h > 0 else 1.0


def pair_counts(y, lab):
    """Pairs with a: same label and cluster, b: same label only, c: same cluster only, d: neither."""
    M = contingency(y, lab).astype(float)
    pairs = lambda v: (v * (v - 1) / 2).sum()
    a = pairs(M)
    b, c = pairs(M.sum(1)) - a, pairs(M.sum(0)) - a
    return a, b, c, pairs(np.array([M.sum()])) - a - b - c


def rand_index(y, lab):
    a, b, c, d = pair_counts(y, lab)
    return float((a + d) / (a + b + c + d))


def jaccard(y, lab):
    a, b, c, _ = pair_counts(y, lab)
    return float(a / (a + b + c))


def external(y, lab):
    return {"acc": accuracy(y, lab), "mi": mutual_information(y, lab), "nmi": nmi(y, lab),
            "rand": rand_index(y, lab), "jaccard": jaccard(y, lab)}
