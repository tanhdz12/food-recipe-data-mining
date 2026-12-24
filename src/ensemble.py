"""Phase 8. Ensemble error theory, voting and error correlation."""
from math import comb

import numpy as np


def ensemble_error(eps, B):
    """e_ens = Σ_{i=⌈B/2⌉..B} C(B, i) εⁱ (1 - ε)^(B-i): probability that most of B independent models are wrong."""
    return sum(comb(B, i) * eps ** i * (1 - eps) ** (B - i) for i in range(B // 2 + 1, B + 1))


def majority_vote(preds, tie_break=0):
    """preds: (n_models, n) integer labels. Ties follow model tie_break."""
    preds = np.asarray(preds)
    k = preds.max() + 1
    votes = np.stack([(preds == c).sum(0) for c in range(k)])
    tied = votes == votes.max(0)
    lead = preds[tie_break]
    ok = tied[lead, np.arange(preds.shape[1])]
    return np.where(ok, lead, votes.argmax(0))


def error_correlation(y, preds):
    """Pearson correlation between 0/1 error vectors. Near 0 supports the independence assumption."""
    E = (np.asarray(preds) != np.asarray(y)[None]).astype(float)
    return np.corrcoef(E)
