"""Phase 4. Scaling. fit sees training rows only, so nothing leaks from the test set."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class MinMax(BaseEstimator, TransformerMixin):
    """f' = (f - fmin) / (fmax - fmin). Used for k-NN, K-means and SOM."""

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.min_ = X.min(axis=0)
        span = X.max(axis=0) - self.min_
        self.span_ = np.where(span == 0, 1.0, span)
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.min_) / self.span_


class ZScore(BaseEstimator, TransformerMixin):
    """f' = (f - μ) / σ. Used for Logistic Regression, SVM and PCA."""

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.mean_ = X.mean(axis=0)
        s = X.std(axis=0)
        self.std_ = np.where(s == 0, 1.0, s)
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mean_) / self.std_


class Log1p(BaseEstimator, TransformerMixin):
    """log(1 + x) for right-skewed columns (calories, minutes) before scaling."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.log1p(np.asarray(X, float))
