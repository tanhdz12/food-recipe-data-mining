"""Phase 6. K-means, AHC, DBSCAN and SOM implemented with numpy."""
from collections import deque

import numpy as np
from sklearn.neighbors import NearestNeighbors


def assign(X, W, chunk=20000):
    """argmin_k ‖x - w_k‖² for every point. Returns labels and squared distances."""
    lab, d2 = np.empty(len(X), int), np.empty(len(X))
    wn = (W ** 2).sum(1)
    for s in range(0, len(X), chunk):
        B = X[s:s + chunk]
        D = (B ** 2).sum(1)[:, None] + wn[None] - 2 * B @ W.T
        lab[s:s + chunk] = D.argmin(1)
        d2[s:s + chunk] = np.maximum(D.min(1), 0)
    return lab, d2


def _plusplus(X, k, rng):
    """k-means++ seeding: a new centre is drawn with probability proportional to its squared distance."""
    W = [X[rng.integers(len(X))]]
    d2 = ((X - W[0]) ** 2).sum(1)
    for _ in range(1, k):
        p = d2 / d2.sum() if d2.sum() > 0 else None
        W.append(X[rng.choice(len(X), p=p)])
        d2 = np.minimum(d2, ((X - W[-1]) ** 2).sum(1))
    return np.array(W)


def kmeans(X, k, n_init=3, max_iter=100, tol=1e-6, seed=0):
    """Assign points to the nearest centre, set w_k to the cluster mean, repeat. Keeps the run with lowest SSE."""
    X = np.asarray(X, float)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        W, prev = _plusplus(X, k, rng), np.inf
        for _ in range(max_iter):
            lab, d2 = assign(X, W)
            sse = d2.sum()
            if prev - sse <= tol * max(sse, 1e-12):
                break
            prev = sse
            cnt = np.bincount(lab, minlength=k)
            sums = np.stack([np.bincount(lab, X[:, j], k) for j in range(X.shape[1])], 1)
            W = np.where(cnt[:, None] > 0, sums / np.maximum(cnt, 1)[:, None], W)
            for e in np.flatnonzero(cnt == 0):          # empty cluster: restart at the farthest point
                far = d2.argmax()
                W[e], d2[far] = X[far], 0
        lab, d2 = assign(X, W)
        if best is None or d2.sum() < best[2]:
            best = (lab, W, d2.sum())
    return best


def ahc(X, linkage="complete"):
    """Merge the two closest clusters repeatedly. single: smallest pair distance, complete: largest.

    Returns a scipy-style linkage matrix: [cluster a, cluster b, distance, size].
    """
    X = np.asarray(X, float)
    n = len(X)
    sq = (X ** 2).sum(1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * X @ X.T, 0))
    np.fill_diagonal(D, np.inf)
    ids, size, alive = np.arange(n), np.ones(n, int), np.ones(n, bool)
    nn, nd = D.argmin(1), D.min(1)
    combine = np.minimum if linkage == "single" else np.maximum
    Z = np.empty((n - 1, 4))
    for step in range(n - 1):
        i = int(np.where(alive, nd, np.inf).argmin())
        j = int(nn[i])
        a, b = sorted((ids[i], ids[j]))
        size[i] += size[j]
        Z[step] = a, b, D[i, j], size[i]
        row = combine(D[i], D[j])
        row[[i, j]] = np.inf
        row[~alive] = np.inf
        D[i], D[:, i] = row, row
        D[j], D[:, j], alive[j] = np.inf, np.inf, False
        ids[i] = n + step
        # Recompute nearest neighbours only for the merged cluster and those that pointed to i or j.
        for r in np.flatnonzero(alive & ((nn == i) | (nn == j))):
            nn[r] = D[r].argmin()
            nd[r] = D[r, nn[r]]
        nn[i] = D[i].argmin()
        nd[i] = D[i, nn[i]]
        closer = alive & (D[i] < nd)
        nn[closer], nd[closer] = i, D[i][closer]
    return Z


def cut_tree(Z, k):
    """Cut the dendrogram at k clusters: apply the first n - k merges."""
    n = len(Z) + 1
    parent = np.arange(2 * n - 1)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for s in range(n - k):
        parent[find(int(Z[s, 0]))] = n + s
        parent[find(int(Z[s, 1]))] = n + s
    return np.unique([find(i) for i in range(n)], return_inverse=True)[1]


def dbscan(X, eps, min_pts):
    """A core point has at least min_pts points within eps (itself included). Label -1 is noise."""
    neigh = NearestNeighbors(radius=eps).fit(X).radius_neighbors(X, return_distance=False)
    core = np.array([len(v) >= min_pts for v in neigh])
    lab, c = np.full(len(X), -1), 0
    for s in np.flatnonzero(core):
        if lab[s] != -1:
            continue
        lab[s], queue = c, deque([s])
        while queue:
            for q in neigh[queue.popleft()]:
                if lab[q] == -1:
                    lab[q] = c
                    if core[q]:
                        queue.append(q)
        c += 1
    return lab


class SOM:
    """A rows × cols grid. Each step draws a point x, finds the winning neuron c and updates
    w_i ← w_i + α(t) · β(i, c, t) · (x - w_i), with β = exp(-‖r_i - r_c‖² / 2σ(t)²)."""

    def __init__(self, rows=10, cols=10, steps=50000, alpha=0.5, seed=0):
        self.rows, self.cols, self.steps, self.alpha, self.seed = rows, cols, steps, alpha, seed

    def fit(self, X):
        X = np.asarray(X, float)
        rng = np.random.default_rng(self.seed)
        grid = np.array([(r, c) for r in range(self.rows) for c in range(self.cols)], float)
        W = X[rng.choice(len(X), len(grid), replace=len(X) < len(grid))].copy()
        gd2 = ((grid[:, None] - grid[None]) ** 2).sum(2)
        sigma0 = max(self.rows, self.cols) / 2
        for t, i in enumerate(rng.integers(len(X), size=self.steps)):
            decay = np.exp(-3 * t / self.steps)
            sigma = max(sigma0 * decay, 0.5)
            c = ((W - X[i]) ** 2).sum(1).argmin()
            W += self.alpha * decay * np.exp(-gd2[c] / (2 * sigma ** 2))[:, None] * (X[i] - W)
        self.W_, self.grid_ = W, grid
        return self

    def predict(self, X):
        return assign(np.asarray(X, float), self.W_)[0]

    def quantization_error(self, X):
        """Mean distance from a point to its winning neuron."""
        return float(np.sqrt(assign(np.asarray(X, float), self.W_)[1]).mean())

    def u_matrix(self):
        """Mean distance to adjacent neurons; high values mark cluster borders."""
        W = self.W_.reshape(self.rows, self.cols, -1)
        U = np.zeros((self.rows, self.cols))
        for r in range(self.rows):
            for c in range(self.cols):
                nb = [(r + a, c + b) for a, b in ((0, 1), (1, 0), (0, -1), (-1, 0))
                      if 0 <= r + a < self.rows and 0 <= c + b < self.cols]
                U[r, c] = np.mean([np.linalg.norm(W[r, c] - W[q]) for q in nb])
        return U
