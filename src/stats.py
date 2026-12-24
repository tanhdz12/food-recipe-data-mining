"""Phase 3. Descriptive statistics written directly from their formulas."""
import numpy as np


def mean(X):
    """x̄ = (1/n) Σ x_i"""
    X = np.asarray(X, float)
    return X.sum(axis=0) / len(X)


def variance(X, sample=True):
    """σ² = Σ(x_i - x̄)² / n; the sample variance divides by n - 1."""
    X = np.asarray(X, float)
    return ((X - mean(X)) ** 2).sum(axis=0) / (len(X) - int(sample))


def covariance_matrix(X):
    """C[j, k] = Σ_i (x_ij - x̄_j)(x_ik - x̄_k) / (n - 1). Symmetric d × d matrix."""
    X = np.asarray(X, float)
    A = X - mean(X)
    return A.T @ A / (len(X) - 1)


def correlation_matrix(X):
    """cor(x, y) = cov(x, y) / (σx σy)"""
    C = covariance_matrix(X)
    s = np.sqrt(np.diag(C))
    return C / np.outer(s, s)


def atwater(fat_g, carb_g, protein_g):
    """Energy from the general Atwater factors: 9 kcal/g fat, 4 kcal/g carbohydrate, 4 kcal/g protein."""
    return 9.0 * fat_g + 4.0 * carb_g + 4.0 * protein_g


def r2(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return 1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()
