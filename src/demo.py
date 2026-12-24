"""Demo. One recipe in; diet, calorie level and similar recipes out. Needs the files of phases 1 to 9.

The classifiers are Logistic Regression, because it trains in under a minute. The final diet model of the report is
a random forest combined with the rule."""
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from . import data, tasks, usda
from .config import AUDIT, PROCESSED
from .hybrid import Hybrid
from .models import MODELS, Inputs
from .recommender import ALLOWED, unit_rows

CACHE = PROCESSED / "demo_models.joblib"
CALORIES = ["any", *tasks.LEVELS]


@lru_cache(maxsize=8)
def _read(path, modified):
    return pd.read_csv(path).set_index("phrase") if path.suffix == ".csv" else joblib.load(path)


def read(path):
    """Keep a file in memory between recipes. A changed file is read again."""
    return _read(path, path.stat().st_mtime_ns)


def train():
    """Fit both classifiers on the training rows once, then reuse them."""
    if CACHE.exists():
        return read(CACHE)
    print("first run: training the models, about one minute ...", flush=True)
    df = tasks.load()
    tr = df[df["split"] == "train"]
    out = {"cuts": tasks.tertiles(tr["calories"])}
    for task in ("diet", "calorie"):
        d = tasks.rows(tr, task)
        y, x = tasks.target(d, task, out["cuts"]), Inputs(task).fit(d)
        out[task] = (x, MODELS["Logistic Regression"][0]().fit(x.transform(d), y))
        if task == "diet":
            out["hybrid"] = Hybrid(0.95).fit(d["ingredients"], y)
    joblib.dump(out, CACHE)
    return out


def predict(ingredients, minutes, steps, models):
    """Build one row with the columns of the training data and classify it."""
    table = read(AUDIT / "usda_matches.csv")
    X, _ = usda.recipe_features([ingredients], table)
    row = pd.DataFrame(X, columns=usda.FEATURES).assign(minutes=minutes, n_steps=steps, n_ingredients=len(ingredients))
    row["ingredients"] = [ingredients]
    p = {t: models[t][1].predict_proba(models[t][0].transform(row))[0] for t in ("diet", "calorie")}
    diet = models["hybrid"].predict(row["ingredients"], [p["diet"].argmax()])[0]
    return tasks.DIETS[diet], p["calorie"]


def similar(ingredients, diet="any", calories="any", k=5):
    """The k recipes closest to the ingredients (cosine in the SVD space) that pass both filters."""
    bag, svd = read(PROCESSED / "svd_model.joblib")
    rec = read(PROCESSED / "recommender.joblib")
    v = unit_rows(svd.transform(bag.transform(pd.DataFrame({"ingredients": [ingredients]}))))[0]
    s = rec.E @ v
    ok = np.isin(rec.diet, list(ALLOWED[diet]))
    if calories != "any":
        ok &= rec.level == tasks.LEVELS.index(calories)
    top = np.flatnonzero(ok)
    top = top[np.argsort(-s[top])[:k]]
    out = rec.recipes.loc[top, ["name", "calories"]]
    return out.assign(diet=[tasks.DIETS[i] for i in rec.diet[top]], similarity=s[top].round(2)).reset_index(drop=True)


def run(ingredients, minutes=30, steps=8, diet="any", calories="any"):
    """Print both predictions and return the table of similar recipes, or None when the input cannot be used."""
    if diet not in ALLOWED or calories not in CALORIES or minutes <= 0 or steps <= 0:
        print("diet:", ", ".join(ALLOWED), "| calories:", ", ".join(CALORIES), "| minutes and steps: above 0")
        return None
    models = train()
    phrases = data.normalize_list(ingredients.split(","))
    known = [p for p in phrases if p in models["diet"][0].f.bag_.vocabulary_]
    if not known:
        print("None of these ingredients is in the data. Use English names, for example: chicken breast, rice, onion")
        return None
    print("Ingredients used:", ", ".join(known))
    if len(known) < len(phrases):
        print("Not in the data, left out:", ", ".join(p for p in phrases if p not in known))
    label, p = predict(known, minutes, steps, models)
    lo, hi = models["cuts"]
    print("Predicted diet:", label)
    print("Predicted calorie level:", tasks.LEVELS[p.argmax()], {k: f"{v:.0%}" for k, v in zip(tasks.LEVELS, p)})
    print(f"  low: up to {lo:.0f} kcal per serving, medium: up to {hi:.0f}, high: above {hi:.0f}")
    print(f"Similar recipes (diet: {diet}, calories: {calories}):")
    return similar(known, diet, calories)


def ask(text, default, allowed=None):
    """Repeat the question until the answer is valid. Enter alone takes the default."""
    while True:
        a = input(f"{text} [{default}]: ").strip().lower() or str(default)
        if (a in allowed) if allowed else (a.isdigit() and int(a) > 0):
            return a
        print("Please type", "one of: " + ", ".join(allowed) if allowed else "a whole number above 0")


def interactive(show=print):
    """Ask for a recipe, show the result, and ask for the next one until the ingredients are left empty."""
    while True:
        ingredients = input("Ingredients in English, separated by commas (leave empty to stop): ").strip()
        if not ingredients:
            print("Stopped.")
            return
        minutes, steps = int(ask("Cooking time in minutes", 30)), int(ask("Number of steps", 8))
        diet = ask("Similar recipes for diet: any, vegetarian, vegan", "any", ALLOWED)
        calories = ask("Similar recipes with calories: any, low, medium, high", "any", CALORIES)
        print()
        table = run(ingredients, minutes, steps, diet, calories)
        if table is not None:
            show(table)
        print()
