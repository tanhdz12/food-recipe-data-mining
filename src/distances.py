"""Phase 4. Four distances between two point sets, returned as an n_a × n_b matrix."""
import numpy as np


def euclidean(A, B):
    sq = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T
    return np.sqrt(np.maximum(sq, 0))


def manhattan(A, B):
    return np.stack([np.abs(B - a).sum(1) for a in A])


def chebyshev(A, B):
    return np.stack([np.abs(B - a).max(1) for a in A])


def cosine(A, B):
    """1 - x1·x2 / (‖x1‖‖x2‖). A zero vector is at distance 1 from everything."""
    na, nb = np.linalg.norm(A, axis=1), np.linalg.norm(B, axis=1)
    na, nb = np.where(na == 0, 1, na), np.where(nb == 0, 1, nb)
    return 1 - (A / na[:, None]) @ (B / nb[:, None]).T


METRICS = {"euclidean": euclidean, "manhattan": manhattan,
           "chebyshev": chebyshev, "cosine": cosine}
