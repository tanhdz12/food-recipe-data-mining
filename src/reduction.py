"""Phase 5b. PCA in five steps."""
import numpy as np

from .stats import covariance_matrix


class PCA5:
    """1) subtract the mean  2) covariance matrix C  3) solve Cv = λv
    4) keep the p eigenvectors with the largest λ  5) project Y = VᵀX_adj.  Reconstruction X ≈ VY + x̄."""

    def __init__(self, keep=0.9):
        self.keep = keep            # float in (0, 1): variance share; int: number of components

    def fit(self, X):
        X = np.asarray(X, float)
        self.mean_ = X.mean(axis=0)
        lam, V = np.linalg.eigh(covariance_matrix(X))
        order = np.argsort(lam)[::-1]
        self.eigenvalues_ = np.maximum(lam[order], 0)
        V = V[:, order]
        # Fix the signs so results repeat across machines.
        V = V * np.sign(V[np.abs(V).argmax(axis=0), np.arange(V.shape[1])])
        self.ratio_ = self.eigenvalues_ / self.eigenvalues_.sum()
        if isinstance(self.keep, float):
            self.p_ = int(np.searchsorted(self.ratio_.cumsum(), self.keep - 1e-12) + 1)
        else:
            self.p_ = self.keep
        self.V_ = V[:, :self.p_]
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mean_) @ self.V_

    def inverse(self, Y):
        return Y @ self.V_.T + self.mean_
