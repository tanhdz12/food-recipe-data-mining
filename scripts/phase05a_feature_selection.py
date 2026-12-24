"""Phase 5a. Filter (variance, Laplacian score), wrapper (forward, backward), embedded (Lasso, forest)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import parallel
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Lasso, LogisticRegression

from src import feature_selection as fs
from src import stats, tasks
from src.config import NUMERIC
from src.features import RecipeFeatures
from src.report import save_figure, save_table
from src.scaling import Log1p, ZScore

COLS = [c for c in NUMERIC if c != "calories"]         # nine columns: six % DV, minutes, steps, ingredients


def logit_cv(X, y, F):
    s = [tasks.macro_f1(y[b], LogisticRegression(max_iter=300, class_weight="balanced").fit(X[a], y[a]).predict(X[b]))
         for a, b in F]
    return float(np.mean(s))


def filter_curve(kind, k, d, y, F):
    """Keep the k best ingredient columns of the bag. Ranking uses the training fold only."""
    s = []
    for a, b in F:
        f = RecipeFeatures(("bag",)).fit(d.iloc[a])
        A, B = f.transform(d.iloc[a]), f.transform(d.iloc[b])
        if kind == "variance":
            order = np.argsort(-fs.binary_variance(A))
        elif kind == "laplacian":
            rng = np.random.default_rng(0)
            pool = np.argsort(-fs.binary_variance(A))[:600]      # the score is unstable on near-empty columns
            rows = rng.choice(A.shape[0], min(5000, A.shape[0]), replace=False)
            order = pool[np.argsort(fs.laplacian_score(A[rows][:, pool].toarray()))]
        else:
            order = np.random.default_rng(0).permutation(A.shape[1])
        c = order[:k]
        m = LogisticRegression(max_iter=300, class_weight="balanced").fit(A[:, c], y[a])
        s.append(tasks.macro_f1(y[b], m.predict(B[:, c])))
    return {"part": "filter", "ranking": kind, "k": k, "macro_f1": np.mean(s)}


def wrapper(direction, X, y, F):
    search = fs.forward_search if direction == "forward" else fs.backward_search
    path = search(lambda c: logit_cv(X[:, c], y, F), X.shape[1])
    return {"part": "wrapper", "rows": [{"search": direction, "n_columns": len(c), "macro_f1": s,
                                         "columns": ", ".join(COLS[j] for j in c)} for c, s in path]}


def lasso(alphas, d, y):
    f = RecipeFeatures(("bag",), min_df=30).fit(d)
    X, names, rows, top = f.transform(d), f.names(), [], None
    n = int(0.8 * X.shape[0])
    for a in alphas:
        m = Lasso(alpha=a, max_iter=3000).fit(X[:n], y[:n])
        rows.append({"lambda": a, "non_zero": int((m.coef_ != 0).sum()), "columns": X.shape[1],
                     "r2_holdout": stats.r2(y[n:], m.predict(X[n:]))})
        if 40 <= rows[-1]["non_zero"] and top is None:
            o = np.argsort(-np.abs(m.coef_))[:20]
            top = [{"ingredient": names[j][4:], "coefficient": m.coef_[j]} for j in o]
    return {"part": "lasso", "rows": rows, "top": top}


def forest(d, y):
    f = RecipeFeatures(("bag", "rule")).fit(d)
    m = RandomForestClassifier(150, min_samples_leaf=2, random_state=0).fit(f.transform(d), y)
    o = np.argsort(-m.feature_importances_)[:20]
    return {"part": "forest", "rows": [{"feature": f.names()[j], "importance": m.feature_importances_[j]} for j in o]}


if __name__ == "__main__":
    df = tasks.load()
    tr = df[df["split"] == "train"]
    cuts = tasks.tertiles(tr["calories"])
    d = tasks.sample_groups(tasks.rows(tr, "diet"), 8000)
    y = tasks.target(d, "diet")
    F = tasks.folds(y, d["group"], 3)

    bag = RecipeFeatures(("bag",), min_df=1).fit(tr)
    v = fs.binary_variance(bag.transform(tr))
    n = len(tr)
    save_table(pd.DataFrame([{"min_recipes": k, "variance_threshold": k / n * (1 - k / n),
                              "columns_kept": int((v >= k / n * (1 - k / n) - 1e-15).sum())}
                             for k in (1, 5, 20, 100, 1000)]), "p05a_variance", 7)

    X9 = tr[COLS].to_numpy(float)
    rng = np.random.default_rng(0)
    r = rng.choice(len(tr), 5000, replace=False)
    Z = ZScore().fit_transform(np.log1p(X9[r]))
    save_table(pd.DataFrame({"feature": COLS, "laplacian_score": fs.laplacian_score(Z),
                             "variance_log": np.log1p(X9[r]).var(0)}).sort_values("laplacian_score"), "p05a_laplacian")

    e = tasks.sample_groups(tr, 6000)
    ye = tasks.target(e, "calorie", cuts)
    Xe = ZScore().fit_transform(Log1p().transform(e[COLS]))
    Fe = tasks.folds(ye, e["group"], 3)
    g = tasks.sample_groups(tr, 20000)
    jobs = [(filter_curve, (kind, k, d, y, F)) for k in (25, 100, 400) for kind in ("laplacian", "variance", "random")]
    jobs += [(wrapper, (s, Xe, ye, Fe)) for s in ("forward", "backward")]
    jobs += [(lasso, ([0.03, 0.01, 0.003, 0.001, 0.0003], g, np.log(g["calories"].to_numpy()))), (forest, (d, y))]
    out = parallel.run(jobs)
    part = lambda p: [o for o in out if o["part"] == p]
    t = pd.DataFrame(part("filter")).pivot(index="k", columns="ranking", values="macro_f1")
    save_table(t.reset_index(), "p05a_filter_f1")
    save_table(pd.DataFrame(sum((o["rows"] for o in part("wrapper")), [])), "p05a_wrapper")
    save_table(pd.DataFrame(part("lasso")[0]["rows"]), "p05a_lasso_path")
    save_table(pd.DataFrame(part("lasso")[0]["top"]), "p05a_lasso_top")
    save_table(pd.DataFrame(part("forest")[0]["rows"]), "p05a_forest_importance")

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
    w = pd.DataFrame(sum((o["rows"] for o in part("wrapper")), []))
    for name, q in w.groupby("search", sort=False):
        ax[0].plot(q["n_columns"], q["macro_f1"], marker="o", label=name)
    ax[0].set(title="Wrapper search, calorie level", xlabel="number of columns", ylabel="macro F1 (3-fold)")
    ax[0].legend()
    q = pd.DataFrame(part("forest")[0]["rows"]).iloc[::-1]
    ax[1].barh(q["feature"].str.replace("bag:", ""), q["importance"], color="#2a6fbb")
    ax[1].set(title="Random forest importance, diet", xlabel="mean impurity decrease")
    ax[1].tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    save_figure(fig, "p05a_selection")
