"""Phase 10 and cross-validation comparisons."""
import numpy as np
from scipy import stats as st
from sklearn.metrics import f1_score


def corrected_ttest(a, b, test_train_ratio):
    """Nadeau and Bengio (2003): variance term 1/J + n_test/n_train accounts for overlapping training folds."""
    d = np.asarray(a) - np.asarray(b)
    J, v = len(d), np.var(d, ddof=1)
    if v == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / J + test_train_ratio) * v)
    return float(t), float(2 * st.t.sf(abs(t), J - 1))


def mcnemar(y, p, q):
    """Exact binomial test on the rows that only one of the two models gets right."""
    b, c = int(((p == y) & (q != y)).sum()), int(((p != y) & (q == y)).sum())
    return b, c, float(st.binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0


def holm(pvalues):
    p = np.asarray(pvalues, float)
    o, m = np.argsort(p), len(p)
    adj = np.empty(m)
    adj[o] = np.minimum(np.maximum.accumulate((m - np.arange(m)) * p[o]), 1)
    return adj


def f1_from_confusion(C):
    """Macro F1 for a stack of confusion matrices (..., K, K)."""
    tp = np.diagonal(C, axis1=-2, axis2=-1)
    den = C.sum(-1) + C.sum(-2)
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0).mean(-1)


def bootstrap_f1(y, preds, B=2000, seed=0):
    """Paired bootstrap over rows. Rows with the same (y, prediction tuple) are exchangeable, so counts
    of these patterns are drawn from a multinomial. Returns an array of shape (B, n_models)."""
    y, P = np.asarray(y), np.asarray(preds)
    K = int(max(y.max(), P.max())) + 1
    pat, cnt = np.unique(np.vstack([y, P]).T, axis=0, return_counts=True)
    draws = np.random.default_rng(seed).multinomial(len(y), cnt / len(y), size=B)
    out = np.empty((B, len(P)))
    for m in range(len(P)):
        C = np.zeros((B, K, K))
        for j, row in enumerate(pat):
            C[:, row[0], row[m + 1]] += draws[:, j]
        out[:, m] = f1_from_confusion(C)
    return out


def interval(x, level=0.95):
    a = (1 - level) / 2
    return tuple(np.quantile(x, [a, 1 - a]))


def two_sided_p(diff):
    """Bootstrap p-value: how often the resampled difference crosses zero."""
    d = np.asarray(diff)
    return float(min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1)))


def macro_f1(y, p):
    return f1_score(y, p, average="macro")
