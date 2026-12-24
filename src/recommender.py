"""Phase 9. Scores of every recommender, ranking metrics and the final recommend() function."""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .data import DIETS, LEVELS

ALLOWED = {"vegan": {0}, "vegetarian": {0, 1}, "any": {0, 1, 2}}


def unit_rows(M):
    if sp.issparse(M):
        n = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel())
        return sp.diags(1 / np.where(n == 0, 1, n)) @ M
    n = np.linalg.norm(M, axis=1, keepdims=True)
    return M / np.where(n == 0, 1, n)


def minmax_rows(S):
    lo, hi = S.min(1, keepdims=True), S.max(1, keepdims=True)
    return (S - lo) / np.where(hi > lo, hi - lo, 1)


def leave_last_out(it):
    """Per user: last like is the test item, the one before is validation, the rest is training."""
    it = it.sort_values(["user_id", "date"], kind="stable")
    back = it.groupby("user_id").cumcount(ascending=False)
    return it[back >= 2], it[back == 1], it[back == 0]


def rank_of_target(S, seen, target, seed=0):
    """1-based rank of the target among the items the user has not liked in training. Ties are broken at random."""
    S = S + np.random.default_rng(seed).random(S.shape) * 1e-9
    r = np.arange(len(S))
    t = S[r, target].copy()
    S[seen.nonzero()] = -np.inf
    return 1 + (S > t[:, None]).sum(1)


def metrics(rank, k=10):
    hit = rank <= k
    return hit.astype(float), np.where(hit, 1 / np.log2(rank + 1), 0.0)


class Recommender:
    """Content profile with optional popularity prior, filtered by diet and calorie level.

    recipes: table with id, name, calories; E: L2-normalised item vectors in the same order;
    diet: predicted or tagged diet code; level: calorie level code; popularity: likes in training."""

    def __init__(self, recipes, E, diet, level, popularity, weight=0.5):
        self.recipes, self.E, self.diet, self.level = recipes.reset_index(drop=True), E, np.asarray(diet), np.asarray(level)
        self.pop, self.weight = np.log1p(popularity) / np.log1p(np.max(popularity)), weight
        self.pos = pd.Series(np.arange(len(recipes)), index=recipes["id"].to_numpy())

    def recommend(self, liked_ids, diet="any", calorie=None, k=10):
        liked = self.pos.reindex(liked_ids).dropna().astype(int).to_numpy()
        if len(liked) == 0:
            raise ValueError("none of the liked ids is in the recipe table")
        profile = unit_rows(self.E[liked].mean(0, keepdims=True))[0]
        content = self.E @ profile
        score = self.weight * content + (1 - self.weight) * self.pop
        ok = np.isin(self.diet, list(ALLOWED[diet]))
        if calorie is not None:
            ok &= self.level == LEVELS.index(calorie)
        ok[liked] = False
        top = np.flatnonzero(ok)
        top = top[np.argsort(-score[top])[:k]]
        out = self.recipes.loc[top, ["id", "name", "calories"]].copy()
        out["diet"] = [DIETS[i] for i in self.diet[top]]
        out["similarity"], out["score"] = content[top], score[top]
        return out.reset_index(drop=True)
