"""Phase 10. Refit on all training rows, evaluate on the held-out test set and on Epicurious, test the
hypotheses and analyse the errors."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import parallel
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from src import significance as sig
from src import tasks
from src.config import AUDIT, PDV, PROCESSED, SEED
from src.hybrid import Hybrid, rule_case
from src.models import MODELS, Inputs, rule_predict, scores
from src.report import save_figure, save_table
from src.rules import lexicon_hash

FINAL = {"diet": ["Random Forest", "Linear SVM", "Logistic Regression", "Naive Bayes", "Stratified random"],
         "vegan": ["Random Forest", "Logistic Regression", "Naive Bayes", "Stratified random"],
         "calorie": ["Logistic Regression", "Linear SVM", "Random Forest", "Naive Bayes", "Stratified random"]}


def final_fit(task, name, tr, y, sets, n_jobs=None):
    x, m = Inputs(task).fit(tr), MODELS[name][0]()
    if n_jobs:
        m.set_params(n_jobs=n_jobs)
    m.fit(x.transform(tr), y)
    out = {}
    for k, d in sets.items():
        X = x.transform(d)
        out[k] = (m.predict(X), scores(m, X))
    return task, name, out


def ceiling(tr, y, te):
    c = [*PDV, "minutes", "n_steps", "n_ingredients"]
    m = DecisionTreeClassifier(min_samples_leaf=5, random_state=0).fit(tr[c], y)
    return "calorie", "Experiment A ceiling", {"Food.com test": (m.predict(te[c]), m.predict_proba(te[c]))}


if __name__ == "__main__":
    stored = (AUDIT / "lexicon.sha256").read_text().strip()
    assert stored == lexicon_hash(), "the rule lexicon changed after it was frozen"
    df = tasks.load()
    epi = pd.read_pickle(PROCESSED / "epicurious.pkl")
    epi = epi[epi["diet"].notna()]
    TR, TE = df[df["split"] == "train"], df[df["split"] == "test"]
    cuts = tasks.tertiles(TR["calories"])
    truth, sets, jobs = {}, {}, []
    for task in FINAL:
        tr, te = tasks.rows(TR, task), tasks.rows(TE, task)
        sets[task] = {"Food.com test": te} | ({"Epicurious": epi} if task != "calorie" else {})
        truth[task] = {k: tasks.target(d, task, cuts) for k, d in sets[task].items()}
        y = tasks.target(tr, task, cuts)
        jobs += [(final_fit, (task, m, tr, y, sets[task])) for m in FINAL[task]]
        if task == "calorie":
            jobs.append((ceiling, (tr, y, te)))
    slow = lambda j: j[0] is final_fit and j[1][1] == "Random Forest"
    forests = [j for j in jobs if slow(j)]
    fits = parallel.run([j for j in jobs if not slow(j)])
    fits += [final_fit(*args, n_jobs=parallel.N_JOBS) for _, args in forests]      # threads inside each forest

    pred = {(t, m, k): v for t, m, o in fits for k, v in o.items()}
    lab = tasks.rows(TR, "diet")
    H = Hybrid(0.95).fit(lab["ingredients"], tasks.target(lab, "diet"))
    for k, d in sets["diet"].items():
        for t in ("diet", "vegan"):
            p = rule_predict(d["ingredients"], t)
            pred[t, "Ingredient rule", k] = (p, np.eye(3 if t == "diet" else 2)[p])
        pred["diet", "Hybrid (rule + Random Forest)", k] = (H.predict(d["ingredients"], pred["diet", "Random Forest", k][0]), None)
    print("cases decided by the rule:", H.trusted_, {k: round(v, 3) for k, v in H.purity_.items()})

    rows, boots = [], {}
    for (task, k) in [("calorie", "Food.com test"), *[(t, s) for t in ("diet", "vegan") for s in ("Food.com test", "Epicurious")]]:
        y = truth[task][k]
        ms = [m for (t, m, s) in pred if t == task and s == k]
        B = sig.bootstrap_f1(y, [pred[task, m, k][0] for m in ms], seed=SEED)
        for j, m in enumerate(ms):
            boots[task, m, k] = B[:, j]
            p, s = pred[task, m, k]
            lo, hi = sig.interval(B[:, j])
            rows.append({"task": task, "data": k, "model": m, "n": len(y), "macro_f1": sig.macro_f1(y, p), "ci_low": lo,
                         "ci_high": hi, "accuracy": accuracy_score(y, p),
                         "auc": roc_auc_score(y, s[:, 1]) if task == "vegan" else np.nan})
    final = pd.DataFrame(rows).sort_values(["task", "data", "macro_f1"], ascending=[True, False, False])
    save_table(final, "p10_final")

    # Planned comparisons, Holm-corrected as one family.
    FT, HY, RF, RU = "Food.com test", "Hybrid (rule + Random Forest)", "Random Forest", "Ingredient rule"
    plan = [("H1", "calorie", "Logistic Regression", "Stratified random", FT), ("H1", "calorie", "Experiment A ceiling", "Logistic Regression", FT),
            ("H2", "diet", HY, RF, FT), ("H2", "diet", HY, RU, FT), ("H2", "diet", RF, RU, FT), ("H2", "vegan", RF, RU, FT),
            ("H6", "diet", HY, RU, "Epicurious"), ("H6", "diet", RF, RU, "Epicurious")]
    rows = []
    for h, t, a, b, k in plan:
        y, D = truth[t][k], boots[t, a, k] - boots[t, b, k]
        w, l, pm = sig.mcnemar(y, pred[t, a, k][0], pred[t, b, k][0])
        lo, hi = sig.interval(D)
        rows.append({"hypothesis": h, "task": t, "data": k, "model_a": a, "model_b": b,
                     "f1_difference": sig.macro_f1(y, pred[t, a, k][0]) - sig.macro_f1(y, pred[t, b, k][0]),
                     "ci_low": lo, "ci_high": hi, "p_bootstrap": sig.two_sided_p(D), "only_a_right": w, "only_b_right": l, "p_mcnemar": pm})
    c = pd.DataFrame(rows)
    c["p_bootstrap_holm"], c["p_mcnemar_holm"] = sig.holm(c["p_bootstrap"]), sig.holm(c["p_mcnemar"])
    save_table(c, "p10_tests")

    # Error analysis on the diet task.
    te, y, p = sets["diet"][FT], truth["diet"][FT], pred["diet", HY, FT][0]
    case = rule_case(te["ingredients"])
    e = pd.DataFrame({"rule_sees": case, "error": p != y, "vegan_vegetarian_swap": (p != y) & (p < 2) & (y < 2)})
    g = e.groupby("rule_sees").agg(recipes=("error", "size"), errors=("error", "sum"), error_rate=("error", "mean"),
                                   vegan_vegetarian_swaps=("vegan_vegetarian_swap", "sum")).reset_index()
    save_table(g.assign(share_of_errors=g["errors"] / g["errors"].sum()), "p10_error_cases")
    L = tasks.DIETS
    ex = te.assign(true=[L[i] for i in y], predicted=[L[i] for i in p])[p != y].groupby(["true", "predicted"]).head(2)
    save_table(ex.assign(ingredients=ex["ingredients"].str.join(", ").str.slice(0, 110))[["name", "true", "predicted", "ingredients"]]
               .sort_values(["true", "predicted"]), "p10_error_examples")
    per = []
    for k in sets["diet"]:
        q = precision_recall_fscore_support(truth["diet"][k], pred["diet", HY, k][0])
        per.append(pd.DataFrame({"data": k, "class": L, "precision": q[0], "recall": q[1], "f1": q[2], "support": q[3]}))
    save_table(pd.concat(per), "p10_per_class")
    m = lambda k: ((truth["diet"][k] == 2), (pred["diet", HY, k][0] == 2))
    save_table(pd.DataFrame([{"data": k, "kappa_rule_vs_label": cohen_kappa_score(truth["diet"][k], pred["diet", RU, k][0]),
                              "macro_f1_meat_or_not": sig.macro_f1(*m(k))} for k in sets["diet"]]), "p10_label_agreement")

    # Manual audit: only when a person has filled in the sheet.
    s = pd.read_csv(AUDIT / "audit_sheet.csv").merge(pd.read_csv(AUDIT / "audit_key.csv"), on="id")
    s["annotator_diet"] = s["annotator_diet"].astype("string").str.strip().str.lower()
    done = s[s["annotator_diet"].isin(L)]
    if len(done) < len(s):
        print(f"\nmanual audit: {len(done)} of {len(s)} rows annotated, kappa not computed yet")
    else:
        q = done[done["label"] != "unlabelled"]
        r = rule_predict(done["ingredients"].str.split("; "), "diet")
        save_table(pd.DataFrame([{"pair": "person vs tag", "rows": len(q), "kappa": cohen_kappa_score(q["annotator_diet"], q["label"])},
                                 {"pair": "person vs rule", "rows": len(done), "kappa": cohen_kappa_score(done["annotator_diet"], [L[i] for i in r])}]),
                   "p10_audit")

    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.2), width_ratios=[1.5, 1, 1])
    q = final[final["task"] == "diet"]
    ms = q[q["data"] == FT].sort_values("macro_f1")["model"].tolist()
    for off, (k, col) in zip((0.18, -0.18), ((FT, "#2a6fbb"), ("Epicurious", "#d9822b"))):
        w = q[q["data"] == k].set_index("model").loc[ms]
        ax[0].errorbar(w["macro_f1"], np.arange(len(ms)) + off, xerr=[w["macro_f1"] - w["ci_low"], w["ci_high"] - w["macro_f1"]],
                       fmt="o", color=col, label=k)
    ax[0].set_yticks(range(len(ms)), ms)
    ax[0].set(title="Diet, macro F1 with 95% intervals", xlabel="macro F1")
    ax[0].legend(loc="upper left")
    for x, k in zip(ax[1:], sets["diet"]):
        C = confusion_matrix(truth["diet"][k], pred["diet", HY, k][0])
        P = C / C.sum(1, keepdims=True)
        x.imshow(P, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                x.text(j, i, f"{C[i, j]}\n{P[i, j]:.0%}", ha="center", va="center", color="white" if P[i, j] > 0.55 else "#1f2933")
        x.set_xticks(range(3), L), x.set_yticks(range(3), L), x.grid(False)
        x.set(title=f"Hybrid, {k}", xlabel="predicted", ylabel="tag")
    fig.tight_layout()
    save_figure(fig, "p10_final")
