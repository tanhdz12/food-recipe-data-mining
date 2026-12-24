"""Phase 7. Model definitions. Each entry returns a fresh estimator and the input it expects."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from .config import SEED
from .features import RecipeFeatures
from .rules import counts

BLOCKS = {"diet": ("bag", "tfidf", "rule"), "vegan": ("bag", "tfidf", "rule"),
          "calorie": ("bag", "tfidf", "rule", "usda", "size")}
B = {"class_weight": "balanced"}


class GramSVC(ClassifierMixin, BaseEstimator):
    """SVC with the kernel matrix computed up front. Same solution as SVC(kernel=...), much faster on sparse rows.
    poly: (g x·z + coef0)^degree, rbf: exp(-g ||x - z||^2), with g = 1 / (n_features * var(X))."""

    def __init__(self, kernel="rbf", C=1.0, degree=2, coef0=1.0):
        self.kernel, self.C, self.degree, self.coef0 = kernel, C, degree, coef0

    def _gram(self, X):
        D = (X @ self.X_.T).toarray()
        if self.kernel == "poly":
            return (self.g_ * D + self.coef0) ** self.degree
        n = np.asarray(X.multiply(X).sum(1)).ravel()
        return np.exp(-self.g_ * np.maximum(n[:, None] + self.n_[None] - 2 * D, 0))

    def fit(self, X, y):
        self.X_, self.n_ = X, np.asarray(X.multiply(X).sum(1)).ravel()
        var = self.n_.sum() / np.prod(X.shape) - X.mean() ** 2
        self.g_ = 1 / (X.shape[1] * var)
        self.svc_ = SVC(kernel="precomputed", C=self.C, cache_size=500, class_weight="balanced").fit(self._gram(X), y)
        self.classes_ = self.svc_.classes_
        return self

    def predict(self, X):
        return self.svc_.predict(self._gram(X))

    def decision_function(self, X):
        return self.svc_.decision_function(self._gram(X))


MODELS = {
    "Majority class": (lambda: DummyClassifier(strategy="most_frequent"), "sparse"),
    "Stratified random": (lambda: DummyClassifier(strategy="stratified", random_state=SEED), "sparse"),
    "Naive Bayes": (lambda: MultinomialNB(alpha=0.3), "sparse"),
    "Perceptron": (lambda: Perceptron(random_state=SEED, **B), "sparse"),
    "Logistic Regression": (lambda: LogisticRegression(C=1.0, max_iter=500, **B), "sparse"),
    "Linear SVM": (lambda: LinearSVC(C=0.1, random_state=SEED, **B), "sparse"),
    "SVM polynomial": (lambda: GramSVC("poly", C=1.0, degree=2, coef0=1.0), "sparse"),
    "SVM Gaussian": (lambda: GramSVC("rbf", C=3.0), "sparse"),
    "Decision Tree (Gini)": (lambda: DecisionTreeClassifier(criterion="gini", min_samples_leaf=5, random_state=SEED, **B), "sparse"),
    "Decision Tree (entropy)": (lambda: DecisionTreeClassifier(criterion="entropy", min_samples_leaf=5, random_state=SEED, **B), "sparse"),
    "Random Forest": (lambda: RandomForestClassifier(100, min_samples_leaf=2, class_weight="balanced_subsample",
                                                     random_state=SEED), "sparse"),
}

class Inputs:
    """Sparse features, and a dense min-max scaled version (100 SVD components + rule counts) for k-NN."""

    def __init__(self, task, dense=False):
        self.f, self.dense = RecipeFeatures(BLOCKS[task]), dense

    def fit(self, d):
        self.f.fit(d)
        if self.dense:
            X = self.f.transform(d)
            self.svd = TruncatedSVD(min(100, X.shape[1] - 1), random_state=SEED).fit(X)
        return self

    def transform(self, d):
        X = self.f.transform(d)
        return self.svd.transform(X) if self.dense else X


def scores(model, X):
    """Probabilities if the model has them, else decision values."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    s = model.decision_function(X)
    return np.c_[-s, s] if s.ndim == 1 else s


def rule_predict(ingredients, task):
    c = np.array([counts(x)[:2] for x in ingredients])
    diet = np.where(c[:, 0] > 0, 2, np.where(c[:, 1] > 0, 1, 0))
    return diet if task == "diet" else (diet == 0).astype(int)

