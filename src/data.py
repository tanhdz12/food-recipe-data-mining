"""Phases 1 and 2. Loading, cleaning, labels, groups, split, K-core."""
import ast
import json

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupShuffleSplit

from .config import (K_CORE, MAX_CALORIES, MAX_MINUTES, NUMERIC, PDV, PROCESSED, RAW, SEED, TEST_SIZE, Z_LIMIT)
from .text import match_line, normalize, normalize_list

DIETS = ["vegan", "vegetarian", "meat"]
LEVELS = ["low", "medium", "high"]
MEAT_TAGS = {"meat", "poultry", "seafood", "fish", "shellfish", "beef", "pork", "chicken", "turkey", "lamb-sheep",
             "ham", "bacon", "shrimp", "salmon", "tuna", "crab", "steak", "veal", "duck", "ground-beef",
             "pork-sausage", "chicken-breasts", "whole-chicken", "lobster", "clams", "mussels", "scallops"}
EPI_MEAT = {"Chicken", "Beef", "Meat", "Fish", "Seafood", "Poultry", "Pork", "Lamb", "Turkey", "Shellfish", "Shrimp",
            "Salmon", "Bacon", "Ham", "Duck", "Veal", "Crab", "Tuna", "Lobster", "Scallop", "Clam", "Mussel",
            "Sausage", "Steak", "Prosciutto", "Cod", "Halibut", "Bass", "Ground Beef", "Lamb Chop", "Pork Chop",
            "Beef Tenderloin", "Beef Rib", "Pork Tenderloin", "Rabbit", "Venison", "Oyster", "Squid", "Anchovy"}


def load_raw_recipes():
    df = pd.read_csv(RAW / "RAW_recipes.csv")
    nutrition = pd.DataFrame([[float(x) for x in s[1:-1].split(",")] for s in df["nutrition"]],
                             columns=["calories", *PDV])
    return pd.concat([df.drop(columns="nutrition"), nutrition], axis=1)


def diet_from_tags(tags):
    """Label from the author's tags. None means that the author gave no diet information."""
    if "vegan" in tags:
        return "vegan"
    has_meat = bool(tags & MEAT_TAGS)
    if "vegetarian" in tags:
        return None if has_meat else "vegetarian"       # contradictory tags are dropped
    return "meat" if has_meat else None


def clean(df):
    """Apply the cleaning rules one by one and record how many rows each removes."""
    log = [("raw", len(df), 0)]

    def keep(mask, name):
        nonlocal df
        before = len(df)
        df = df[mask]
        log.append((name, len(df), before - len(df)))

    keep(df["name"].notna(), "missing name")
    keep(df["calories"] > 0, "calories = 0")
    keep(df["calories"] <= MAX_CALORIES, f"calories > {MAX_CALORIES}")
    keep(df["minutes"] <= MAX_MINUTES, "minutes > 1 week")
    df = df.copy()
    df["ingredients"] = [normalize_list(ast.literal_eval(s)) for s in df["ingredients"]]
    keep(df["ingredients"].str.len() > 0, "no ingredients")
    df = df.copy()
    df["name_key"] = df["name"].map(normalize)
    df["ing_key"] = ["|".join(sorted(x)) for x in df["ingredients"]]
    keep(~df.duplicated(["name_key", "ing_key"]), "duplicate name and ingredients")
    return df.reset_index(drop=True), pd.DataFrame(log, columns=["step", "rows_left", "removed"])


def zscore_outliers(df, columns=NUMERIC):
    """|z| > 3 on the log(1 + x) scale, one boolean column per feature."""
    L = np.log1p(df[columns].astype(float))
    return ((L - L.mean()) / L.std(ddof=0)).abs() > Z_LIMIT


def make_groups(df):
    """Connected components of recipes that share a normalised name or an ingredient set."""
    n = len(df)
    a = pd.factorize(df["name_key"])[0]
    b = pd.factorize(df["ing_key"])[0] + a.max() + 1
    rows = np.r_[np.arange(n), np.arange(n)]
    cols = np.r_[a, b] + n
    size = n + b.max() + 1
    return connected_components(coo_matrix((np.ones(2 * n), (rows, cols)), shape=(size, size)), directed=False)[1][:n]


def group_split(groups):
    split = np.array(["train"] * len(groups), dtype=object)
    _, te = next(GroupShuffleSplit(1, test_size=TEST_SIZE, random_state=SEED).split(groups, groups=groups))
    split[te] = "test"
    return split


def kcore(df, k=K_CORE):
    """Drop users and recipes with fewer than k interactions until none is left."""
    while True:
        n = len(df)
        df = df[df.groupby("user_id")["recipe_id"].transform("size") >= k]
        df = df[df.groupby("recipe_id")["user_id"].transform("size") >= k]
        if len(df) == n:
            return df.reset_index(drop=True)


def load_epicurious(vocab):
    """External set. Ingredient lines are mapped to phrases known from Food.com training rows."""
    raw = [r for r in json.loads((RAW / "full_format_recipes.json").read_text(encoding="utf-8")) if r]
    rows = []
    for r in raw:
        cats = set(r.get("categories") or [])
        ing = r.get("ingredients") or []
        if not r.get("title") or not ing:
            continue
        found = dict.fromkeys(p for line in ing for p in match_line(line, vocab))
        meat = bool(cats & EPI_MEAT)
        diet = None
        if not (meat and cats & {"Vegan", "Vegetarian"}):
            diet = "vegan" if "Vegan" in cats else "vegetarian" if "Vegetarian" in cats else "meat" if meat else None
        rows.append((r["title"].strip(), list(found), len(ing), r.get("calories"), diet))
    e = pd.DataFrame(rows, columns=["name", "ingredients", "n_lines", "calories", "diet"])
    e["key"] = [normalize(n) + "#" + "|".join(sorted(i)) for n, i in zip(e["name"], e["ingredients"])]
    e = e[e["ingredients"].str.len() > 0].drop_duplicates("key").drop(columns="key").reset_index(drop=True)
    return e


def load_recipes():
    return pd.read_pickle(PROCESSED / "recipes.pkl")
