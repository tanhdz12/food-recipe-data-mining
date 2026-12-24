"""Phase 5a. Filters (variance, Laplacian score) and wrappers (forward, backward search)."""
import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors


def binary_variance(X):
    """Variance p(1 - p) of each 0/1 column, where p is the share of ones."""
    p = np.asarray(X.mean(axis=0)).ravel()
    return p * (1 - p)


def laplacian_score(X, k=10, t=None):
    """L_r = Σ_ij (f_ri - f_rj)² S_ij / (Var_D(f_r)); a small score means the feature keeps local structure.

    S_ij = exp(-‖x_i - x_j‖² / t) if i is a k-NN of j or j of i, else 0.
    The numerator uses the identity Σ_ij (f_i - f_j)² S_ij = 2 fᵀ(D - S)f. As in He, Cai and Niyogi (2005)
    the factor 2 is dropped: the score is fᵀLf / fᵀDf with f centred by its D-weighted mean.
    """
    X = np.asarray(X, float)
    n = len(X)
    dist, idx = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    rows = np.repeat(np.arange(n), k + 1)
    cols, d2 = idx.ravel(), dist.ravel() ** 2
    off = rows != cols
    t = t or d2[off].mean() or 1.0
    S = sp.csr_matrix((np.exp(-d2[off] / t), (rows[off], cols[off])), shape=(n, n))
    S = S.maximum(S.T)
    D = np.asarray(S.sum(axis=1)).ravel()
    F = X - (D @ X) / D.sum()
    den = (F ** 2 * D[:, None]).sum(axis=0)
    num = den - (F * (S @ F)).sum(axis=0)
    return np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1), np.inf)


def forward_search(score, n_features):
    """Start empty; each step adds the column with the best CV score. Returns the whole path."""
    chosen, path = [], []
    while len(chosen) < n_features:
        cand = [(score(chosen + [j]), j) for j in range(n_features) if j not in chosen]
        s, j = max(cand)
        chosen = chosen + [j]
        path.append((list(chosen), s))
    return path


def backward_search(score, n_features):
    """Start from all columns; each step drops the column whose removal keeps the best CV score."""
    chosen = list(range(n_features))
    path = [(list(chosen), score(chosen))]
    while len(chosen) > 1:
        cand = [(score([c for c in chosen if c != j]), j) for j in chosen]
        s, j = max(cand)
        chosen = [c for c in chosen if c != j]
        path.append((list(chosen), s))
    return path
