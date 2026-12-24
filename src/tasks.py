"""The three classification tasks, folds and scores shared by phases 4 to 10."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from .config import N_FOLDS, PROCESSED, SEED
from .data import DIETS, LEVELS, load_recipes

TASKS = {"calorie": LEVELS, "diet": DIETS, "vegan": ["not vegan", "vegan"]}


def load():
    df = pd.concat([load_recipes(), pd.read_pickle(PROCESSED / "usda_features.pkl")], axis=1)
    return df


def tertiles(train_calories):
    return np.quantile(train_calories, [1 / 3, 2 / 3])


def target(df, task, cuts=None):
    """Integer labels, following the order of TASKS[task]."""
    if task == "calorie":
        return np.digitize(df["calories"], cuts, right=True)
    if task == "diet":
        return df["diet"].map({d: i for i, d in enumerate(DIETS)}).to_numpy(int)
    return (df["diet"] == "vegan").to_numpy(int)


def rows(df, task):
    return df if task == "calorie" else df[df["diet"].notna()]


def sample_groups(df, n, seed=SEED):
    """About n rows made of whole groups, so that grouped folds stay valid."""
    if n is None or len(df) <= n:
        return df
    g = df["group"].to_numpy()
    order = np.random.default_rng(seed).permutation(np.unique(g))
    size = pd.Series(1, index=g).groupby(level=0).sum().loc[order].cumsum()
    return df[np.isin(g, size.index[size <= n])]


def folds(y, groups, k=N_FOLDS):
    return list(StratifiedGroupKFold(k, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y, groups))


def macro_f1(y, p):
    return f1_score(y, p, average="macro")
