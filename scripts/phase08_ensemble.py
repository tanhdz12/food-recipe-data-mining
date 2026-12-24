"""Phase 8. Ensemble error in theory and practice, voting, bagging, random forest, hybrid with the rule."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import parallel
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from src import ensemble as en
from src import significance as sig
from src import tasks
from src.config import PROCESSED
from src.hybrid import Hybrid, rule_case
from src.models import MODELS, Inputs, rule_predict
from src.report import save_figure, save_table

SIZES = (1, 5, 11, 25, 51, 101)


def grow(kind, d, y, a, b, fold, seeds):
    """Trees on bootstrap samples. Random forest also draws m = sqrt(d) features per split."""
    x = Inputs("vegan").fit(d.iloc[a])
    A, B = x.transform(d.iloc[a]), x.transform(d.iloc[b])
    P = []
    for i in seeds:
        r = np.random.default_rng([fold, i]).integers(0, len(a), len(a))
        t = DecisionTreeClassifier(max_features="sqrt" if kind == "random forest" else None, random_state=i)
        P.append(t.fit(A[r], y[a][r]).predict(B))
    return {"kind": kind, "fold": fold, "trees": np.array(P)}


def bagging(kind, fold, P, yb):
    err = (P != yb).mean(1)
    corr = en.error_correlation(yb, P[:25])
    out = []
    for n in SIZES:
        eps = err[:n].mean()
        out.append({"method": kind, "fold": fold, "trees": n, "mean_tree_error": eps,
                    "formula_error": en.ensemble_error(eps, n), "measured_error": (en.majority_vote(P[:n]) != yb).mean(),
                    "error_correlation": corr[np.triu_indices(25, 1)].mean()})
    return out


def diet_fold(name, d, y, a, b, fold):
    x = Inputs("diet").fit(d.iloc[a])
    m = MODELS[name][0]().fit(x.transform(d.iloc[a]), y[a])
    return {"model": name, "fold": fold, "rows": b, "pred": m.predict(x.transform(d.iloc[b]))}


if __name__ == "__main__":
    df = tasks.load()
    tr = df[df["split"] == "train"]
    cuts = tasks.tertiles(tr["calories"])

    # Bagging and random forest against the independence formula, vegan task.
    d = tasks.sample_groups(tasks.rows(tr, "vegan"), 10000)
    y = tasks.target(d, "vegan")
    F = tasks.folds(y, d["group"])
    full = tasks.rows(tr, "diet")
    yf = tasks.target(full, "diet")
    Ff = tasks.folds(yf, full["group"])
    jobs = [(diet_fold, (m, full, yf, a, b, i)) for m in ("Random Forest", "Logistic Regression", "Linear SVM")
            for i, (a, b) in enumerate(Ff)]
    chunks = np.array_split(np.arange(max(SIZES)), 5)
    keys = [(k, i) for i in range(3) for k in ("bagging", "random forest")]
    jobs += [(grow, (k, d, y, *F[i], i, c)) for k, i in keys for c in chunks]
    out = parallel.run(jobs)
    t = []
    for k, i in keys:
        P = np.vstack([o["trees"] for o in out if o.get("kind") == k and o["fold"] == i])
        t += bagging(k, i, P, y[F[i][1]])
    t = pd.DataFrame(t)
    t = t.groupby(["method", "trees"]).mean(numeric_only=True).drop(columns="fold").reset_index()
    save_table(t, "p08_bagging")

    # Voting of four different models on the out-of-fold predictions of phase 7.
    saved = pd.read_pickle(PROCESSED / "oof.pkl")
    rows, corr = [], {}
    for task in tasks.TASKS:
        q = tasks.sample_groups(tasks.rows(tr, task), 10000)
        yt = tasks.target(q, task, cuts)
        members = ["Logistic Regression", "Linear SVM", "Naive Bayes", saved["best_knn"][task]]
        P = np.zeros((4, len(yt)), int)
        for r in saved["out"]:
            if r["task"] == task and r["model"] in members:
                P[members.index(r["model"]), r["rows"]] = r["pred"]
        fold = np.zeros(len(yt), int)
        for r in saved["out"]:
            if r["task"] == task and r["model"] == members[0]:
                fold[r["rows"]] = r["fold"]
        vote, corr[task] = en.majority_vote(P), en.error_correlation(yt, P)
        f1 = lambda p: np.array([tasks.macro_f1(yt[fold == i], p[fold == i]) for i in range(5)])
        single = [f1(p) for p in P]
        best = int(np.argmax([s.mean() for s in single]))
        e = (P != yt).mean(1)
        rows.append({"task": task, "best_member": members[best], "best_member_f1": single[best].mean(),
                     "vote_f1": f1(vote).mean(), "p_corrected_t": sig.corrected_ttest(f1(vote), single[best], 1 / 4)[1],
                     "mean_member_error": e.mean(), "best_member_error": e.min(),
                     "formula_error_3_of_4": en.ensemble_error(e.mean(), 4), "vote_error": (vote != yt).mean(),
                     "mean_error_correlation": corr[task][np.triu_indices(4, 1)].mean()})
    save_table(pd.DataFrame(rows), "p08_voting")

    # Hybrid on the full training part.
    preds = {m: np.zeros(len(yf), int) for m in ("Random Forest", "Logistic Regression", "Linear SVM")}
    for o in out:
        if "model" in o:
            preds[o["model"]][o["rows"]] = o["pred"]
    ing = full["ingredients"].to_numpy()
    preds["Ingredient rule"] = rule_predict(ing, "diet")
    base, purity = list(preds), []
    for m in ("Random Forest", "Linear SVM"):
        for level in (0.90, 0.95, 0.98):
            h = np.zeros(len(yf), int)
            for a, b in Ff:
                H = Hybrid(level).fit(ing[a], yf[a])
                h[b] = H.predict(ing[b], preds[m][b])
            preds[f"Hybrid {m}, purity {level:.2f}"] = h
            purity.append({"model": m, "purity": level, "rule_decides_for": ", ".join(sorted(H.trusted_)) or "nothing"})
    preds["Vote RF + LR + SVM"] = en.majority_vote([preds[m] for m in base[:3]])
    rows = [{"model": m, **{f"fold{i}": tasks.macro_f1(yf[b], p[b]) for i, (_, b) in enumerate(Ff)}} for m, p in preds.items()]
    t = pd.DataFrame(rows).set_index("model")
    top = t.mean(axis=1).idxmax()
    res = pd.DataFrame({"macro_f1": t.mean(axis=1), "std": t.std(axis=1), "accuracy": [np.mean(preds[m] == yf) for m in t.index]})
    tests = {m: sig.corrected_ttest(t.loc[top], t.loc[m], 1 / 4)[1] for m in t.index if m != top}
    res["p_vs_best_holm"] = pd.Series(dict(zip(tests, sig.holm(list(tests.values())))))
    save_table(res.sort_values("macro_f1", ascending=False).reset_index(), "p08_hybrid")
    save_table(pd.DataFrame(purity), "p08_hybrid_cases")
    c = rule_case(ing)
    save_table(pd.crosstab(pd.Series(c, name="rule_sees"), pd.Series([tasks.DIETS[i] for i in yf], name="tag"),
                           normalize="index").assign(recipes=pd.Series(c).value_counts()).reset_index(), "p08_rule_cases")
    pd.to_pickle(preds, PROCESSED / "oof_full_diet.pkl")

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
    b = pd.read_csv(Path(__file__).resolve().parents[1] / "reports/results/p08_bagging.csv")
    for (m, q), col in zip(b.groupby("method"), ("#2a6fbb", "#d9822b")):
        ax[0].plot(q["trees"], q["measured_error"], marker="o", color=col, label=f"{m}, measured")
        ax[0].plot(q["trees"], q["formula_error"], ls="--", color=col, label=f"{m}, formula")
    ax[0].set(title="Error of an ensemble of trees, vegan", xlabel="trees", ylabel="error rate")
    ax[0].legend(fontsize=8)
    eps = np.linspace(0.01, 0.99, 99)
    ax[1].plot(eps, [en.ensemble_error(e, 25) for e in eps], label="25 independent models")
    ax[1].plot(eps, eps, ls="--", color="#66727f", label="single model")
    ax[1].set(title="Formula: ensemble error", xlabel="error of one model", ylabel="error of the majority vote")
    ax[1].legend(fontsize=8)
    im = ax[2].imshow(corr["diet"], cmap="Blues", vmin=0, vmax=1)
    L = ["LR", "SVM", "NB", "k-NN"]
    ax[2].set_xticks(range(4), L), ax[2].set_yticks(range(4), L), ax[2].grid(False)
    for i in range(4):
        for j in range(4):
            v = corr["diet"][i, j]
            ax[2].text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.55 else "#1f2933")
    ax[2].set_title("Correlation of errors, diet")
    fig.colorbar(im, ax=ax[2], shrink=0.8)
    fig.tight_layout()
    save_figure(fig, "p08_ensemble")
