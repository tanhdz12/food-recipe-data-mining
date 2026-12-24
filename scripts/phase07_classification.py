"""Phase 7. Compare classifiers on the three tasks with 5-fold grouped cross-validation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import parallel
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score, roc_curve
from sklearn.tree import DecisionTreeClassifier

from src import feature_selection as fs  # noqa: F401
from src import significance as sig
from src import tasks
from src.config import NUMERIC, PDV, PROCESSED
from src.features import RecipeFeatures
from src.models import MODELS, Inputs, rule_predict, scores
from src.report import save_figure, save_table
from src.scaling import Log1p, ZScore

N = 10000                 # every model sees the same rows; kernel SVM and k-NN do not scale to 85,000
METRICS = ("euclidean", "manhattan", "chebyshev", "cosine")
CEILING = [*PDV, "minutes", "n_steps", "n_ingredients"]


def fit_fold(task, name, d, y, a, b, fold):
    x = Inputs(task).fit(d.iloc[a])
    m = MODELS[name][0]().fit(x.transform(d.iloc[a]), y[a])
    B = x.transform(d.iloc[b])
    return {"task": task, "model": name, "fold": fold, "rows": b, "pred": m.predict(B), "score": scores(m, B)}


def knn_fold(task, metric, d, y, a, b, fold):
    """One neighbour search with k = 10 gives the votes for every smaller k."""
    from sklearn.neighbors import NearestNeighbors
    x = Inputs(task, dense=True).fit(d.iloc[a])
    A, B = x.transform(d.iloc[a]), x.transform(d.iloc[b])
    lo, hi = A.min(0), A.max(0)
    A, B = (A - lo) / (hi - lo), (B - lo) / (hi - lo)
    near = NearestNeighbors(n_neighbors=10, metric=metric, algorithm="brute").fit(A).kneighbors(B)[1]
    out = []
    for k in (1, 3, 5, 10):
        share = np.stack([(y[a][near[:, :k]] == c).mean(1) for c in range(y.max() + 1)], 1)
        out.append({"task": task, "model": f"k-NN (k={k}, {metric})", "fold": fold, "rows": b,
                    "pred": share.argmax(1), "score": share})
    return out


def ceiling_fold(kind, d, y, a, b, fold):
    """Experiment A: calorie level from the nutrition columns. An upper bound, because of the Atwater formula."""
    A, B = d.iloc[a][CEILING].to_numpy(float), d.iloc[b][CEILING].to_numpy(float)
    if kind == "tree":
        m = DecisionTreeClassifier(min_samples_leaf=5, random_state=0)
    else:
        L, z = Log1p(), ZScore()
        A = z.fit(L.transform(A)).transform(L.transform(A))
        B = z.transform(L.transform(B))
        m = LogisticRegression(max_iter=500)
    m.fit(A, y[a])
    return {"task": "calorie", "model": f"Experiment A ceiling ({kind})", "fold": fold, "rows": b,
            "pred": m.predict(B), "score": m.predict_proba(B)}


def curve_point(task, name, n, d, y, a, b):
    a = np.random.default_rng(0).permutation(a)[:n]
    x = Inputs(task).fit(d.iloc[a])
    m = MODELS[name][0]().fit(x.transform(d.iloc[a]), y[a])
    return {"task": task, "model": name, "train_rows": len(a), "macro_f1": tasks.macro_f1(y[b], m.predict(x.transform(d.iloc[b])))}


def split_criteria(d, y):
    """Entropy gain and Gini decrease of a split on one ingredient."""
    f = RecipeFeatures(("bag",), min_df=50).fit(d)
    X = f.transform(d)
    H = lambda P: -(P * np.log2(np.where(P > 0, P, 1))).sum(-1)
    G = lambda P: 1 - (P ** 2).sum(-1)
    Y = np.eye(y.max() + 1)[y]
    n1 = np.asarray(X.sum(0)).ravel()
    one = X.T @ Y
    zero = Y.sum(0) - one
    P1, P0, w = one / n1[:, None], zero / (len(y) - n1)[:, None], n1 / len(y)
    P = Y.mean(0)
    gain, gini = H(P) - w * H(P1) - (1 - w) * H(P0), G(P) - w * G(P1) - (1 - w) * G(P0)
    o = np.argsort(-gain)[:15]
    return pd.DataFrame({"ingredient": [f.names()[j][4:] for j in o], "recipes": n1[o].astype(int),
                         "information_gain_bits": gain[o], "gini_decrease": gini[o]})


if __name__ == "__main__":
    df = tasks.load()
    tr = df[df["split"] == "train"]
    cuts = tasks.tertiles(tr["calories"])
    data, jobs = {}, []
    for task in tasks.TASKS:
        d = tasks.sample_groups(tasks.rows(tr, task), N)
        y = tasks.target(d, task, cuts)
        F = tasks.folds(y, d["group"])
        data[task] = (d, y, F)
        for i, (a, b) in enumerate(F):
            jobs += [(fit_fold, (task, m, d, y, a, b, i)) for m in MODELS]
            jobs += [(knn_fold, (task, m, d, y, a, b, i)) for m in METRICS]
            if task == "calorie":
                jobs += [(ceiling_fold, (k, d, y, a, b, i)) for k in ("tree", "logistic regression")]
    jobs.sort(key=lambda j: -("SVM" in str(j[1][1]) and "Linear" not in str(j[1][1])))      # long jobs first
    out = [r for o in parallel.run(jobs) for r in (o if isinstance(o, list) else [o])]
    for task in ("diet", "vegan"):
        d, y, F = data[task]
        p = rule_predict(d["ingredients"], task)
        out += [{"task": task, "model": "Ingredient rule", "fold": i, "rows": b, "pred": p[b],
                 "score": np.eye(y.max() + 1)[p[b]]} for i, (_, b) in enumerate(F)]

    rows = []
    for r in out:
        d, y, _ = data[r["task"]]
        t = y[r["rows"]]
        rows.append({"task": r["task"], "model": r["model"], "fold": r["fold"], "macro_f1": tasks.macro_f1(t, r["pred"]),
                     "accuracy": accuracy_score(t, r["pred"]),
                     "auc": roc_auc_score(t, r["score"][:, 1]) if r["task"] == "vegan" else np.nan})
    folds = pd.DataFrame(rows)
    knn = folds[folds["model"].str.startswith("k-NN")]
    grid = knn.groupby(["task", "model"])["macro_f1"].mean().reset_index()
    grid[["k", "distance"]] = grid["model"].str.extract(r"k=(\d+), (\w+)")
    grid["k"] = grid["k"].astype(int)
    save_table(grid.pivot(index=["task", "k"], columns="distance", values="macro_f1").reset_index(), "p07_knn")
    best_knn = grid.loc[grid.groupby("task")["macro_f1"].idxmax()].set_index("task")["model"].to_dict()

    lines = []
    for task in tasks.TASKS:
        q = folds[(folds["task"] == task) & (~folds["model"].str.startswith("k-NN") | (folds["model"] == best_knn[task]))]
        w = q.pivot(index="fold", columns="model", values="macro_f1")
        real = [m for m in w if m not in ("Majority class", "Stratified random") and "Experiment" not in m]
        top = w[real].mean().idxmax()
        tests = {m: sig.corrected_ttest(w[top], w[m], 1 / 4) for m in real if m != top}
        adj = dict(zip(tests, sig.holm([p for _, p in tests.values()])))
        for m in w.mean().sort_values(ascending=False).index:
            s = q[q["model"] == m]
            lines.append({"task": task, "model": m, "macro_f1": s["macro_f1"].mean(), "std": s["macro_f1"].std(),
                          "accuracy": s["accuracy"].mean(), "auc": s["auc"].mean(), "p_vs_best_holm": adj.get(m, np.nan)})
    save_table(pd.DataFrame(lines), "p07_models")
    pd.to_pickle({"out": [r for r in out if not r["model"].startswith("k-NN") or r["model"] == best_knn[r["task"]]],
                  "best_knn": best_knn}, PROCESSED / "oof.pkl")

    save_table(split_criteria(*[data["vegan"][i] for i in (0, 1)]), "p07_information_gain")

    # Learning curves on one grouped split of the full training part.
    jobs = []
    for task in ("diet", "calorie"):
        d = tasks.rows(tr, task)
        y = tasks.target(d, task, cuts)
        a, b = tasks.folds(y, d["group"])[0]
        for n in (2000, 8000, 32000, len(a)):
            jobs += [(curve_point, (task, m, n, d, y, a, b)) for m in ("Naive Bayes", "Logistic Regression", "Linear SVM")]
    curve = pd.DataFrame(parallel.run(jobs))
    save_table(curve, "p07_learning_curve")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, task in zip(ax, ("diet", "calorie")):
        for m, q in curve[curve["task"] == task].groupby("model"):
            a.plot(q["train_rows"], q["macro_f1"], marker="o", label=m)
        a.set(xscale="log", title=f"Learning curve, {task}", xlabel="training recipes", ylabel="macro F1")
        a.legend()
    save_figure(fig, "p07_learning_curve")

    show = {"diet": "Logistic Regression", "calorie": "Logistic Regression"}
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4))
    for a, (task, m) in zip(ax, show.items()):
        q = [r for r in out if r["task"] == task and r["model"] == m]
        t, p = np.concatenate([data[task][1][r["rows"]] for r in q]), np.concatenate([r["pred"] for r in q])
        C = confusion_matrix(t, p)
        P = C / C.sum(1, keepdims=True)
        a.imshow(P, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                a.text(j, i, f"{C[i, j]}\n{P[i, j]:.0%}", ha="center", va="center", color="white" if P[i, j] > 0.55 else "#1f2933")
        L = tasks.TASKS[task]
        a.set_xticks(range(3), L), a.set_yticks(range(3), L), a.grid(False)
        a.set(title=f"{task}: {m}", xlabel="predicted", ylabel="true")
        pr = precision_recall_fscore_support(t, p)
        save_table(pd.DataFrame({"class": L, "precision": pr[0], "recall": pr[1], "f1": pr[2], "support": pr[3]}),
                   f"p07_per_class_{task}")
    for m in ("Logistic Regression", "Random Forest", "Naive Bayes", best_knn["vegan"], "Ingredient rule"):
        q = [r for r in out if r["task"] == "vegan" and r["model"] == m]
        t, s = np.concatenate([data["vegan"][1][r["rows"]] for r in q]), np.concatenate([r["score"][:, 1] for r in q])
        fpr, tpr, _ = roc_curve(t, s)
        ax[2].plot(fpr, tpr, lw=1.6, label=f"{m} (AUC {roc_auc_score(t, s):.3f})")
    ax[2].plot([0, 1], [0, 1], color="#66727f", ls="--", lw=1)
    ax[2].set(title="ROC, vegan against the rest", xlabel="false positive rate", ylabel="true positive rate")
    ax[2].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    save_figure(fig, "p07_confusion_roc")
