"""Phase 9. Recommenders compared on the last like of every user, then filtered examples."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import parallel
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src import clustering as cl
from src import recommender as rec
from src import significance as sig
from src import tasks
from src.config import PROCESSED, SEED
from src.hybrid import Hybrid
from src.models import MODELS, Inputs
from src.report import save_figure, save_table

METHODS = ["Random", "Popularity", "Recipe clusters", "User clusters", "Content (ingredients)", "Content (SVD)",
           "Item-based CF"]


def score_batch(name, u, R, E, T, pop, rc, uc_pop, user_cluster):
    """Scores of the users u for every item. R: training likes, E: SVD vectors, T: IDF-weighted bags."""
    Ru = R[u]
    if name == "Random":
        return np.random.default_rng(int(u[0])).random((len(u), R.shape[1]))
    if name == "Popularity":
        return np.tile(np.log1p(pop), (len(u), 1))
    if name == "Recipe clusters":              # share of the user's likes in the cluster times popularity in it
        C = sp.csr_matrix((np.ones(len(rc)), (np.arange(len(rc)), rc)))
        share = (Ru @ C).toarray() / Ru.sum(1).reshape(-1, 1)
        return np.asarray(share)[:, rc] * np.log1p(pop)
    if name == "User clusters":                # popularity among users of the same cluster
        return np.log1p(uc_pop[user_cluster[u]])
    if name == "Content (ingredients)":
        return (rec.unit_rows(Ru @ T) @ T.T).toarray()
    if name == "Content (SVD)":
        return rec.unit_rows(np.asarray(Ru @ E)) @ E.T
    Rn = R @ sp.diags(1 / np.sqrt(np.maximum(pop, 1)))        # item cosine similarity summed over the user's likes
    return ((Ru @ sp.diags(1 / np.sqrt(np.maximum(pop, 1)))) @ Rn.T @ Rn).toarray()


def ranks(u, target, seen, wC, args):
    """Ranks of the target for every method and for content + popularity blends."""
    out, S = {}, seen[u]
    for m in METHODS:
        out[m] = rec.rank_of_target(score_batch(m, u, *args), S, target[u])
    c = rec.minmax_rows(score_batch("Content (SVD)", u, *args))
    i = rec.minmax_rows(score_batch("Item-based CF", u, *args))
    p = rec.minmax_rows(score_batch("Popularity", u, *args))
    for w in wC:
        out[f"Content + popularity, w={w}"] = rec.rank_of_target(w * c + (1 - w) * p, S, target[u])
        out[f"Item CF + content, w={w}"] = rec.rank_of_target(w * c + (1 - w) * i, S, target[u])
    return out


def fill_diet(df):
    """Author tag when there is one, otherwise the hybrid of phase 8 trained on tagged training recipes."""
    lab = df["diet"].notna().to_numpy()
    tr = df[(df["split"] == "train") & lab]
    y, x = tasks.target(tr, "diet"), Inputs("diet").fit(tr)
    m = MODELS["Random Forest"][0]().set_params(n_jobs=parallel.N_JOBS).fit(x.transform(tr), y)
    un = df[~lab]
    code = np.empty(len(df), int)
    code[lab] = tasks.target(df[lab], "diet")
    code[~lab] = Hybrid(0.95).fit(tr["ingredients"], y).predict(un["ingredients"], m.predict(x.transform(un)))
    return code


if __name__ == "__main__":
    df = tasks.load()
    it = pd.read_pickle(PROCESSED / "interactions.pkl")
    items = np.sort(it["recipe_id"].unique())
    row_of = pd.Series(np.arange(len(df)), index=df["id"])
    r = row_of[items].to_numpy()
    E = rec.unit_rows(np.load(PROCESSED / "svd100.npy")[r])
    bag = joblib.load(PROCESSED / "svd_model.joblib")[0]
    X = bag.transform(df.iloc[r])
    T = rec.unit_rows(X @ sp.diags(np.log(X.shape[0] / np.maximum(np.asarray(X.sum(0)).ravel(), 1)))).tocsr()
    it["u"], users = pd.factorize(it["user_id"], sort=True)
    it["i"] = np.searchsorted(items, it["recipe_id"])
    train, val, test = rec.leave_last_out(it)
    n_u, n_i = len(users), len(items)
    mat = lambda d: sp.csr_matrix((np.ones(len(d)), (d["u"], d["i"])), shape=(n_u, n_i))
    vt, tt = val.sort_values("u")["i"].to_numpy(), test.sort_values("u")["i"].to_numpy()

    def evaluate(R, target, who, k_users, weights, seen):
        pop = np.asarray(R.sum(0)).ravel()
        prof = rec.unit_rows(np.asarray(R @ E))
        uc = cl.kmeans(prof, k_users, n_init=2, max_iter=50, seed=SEED)[0]
        M = sp.csr_matrix((np.ones(n_u), (uc, np.arange(n_u))), shape=(k_users, n_u))
        args = (R, E, T, pop, np.load(PROCESSED / "recipe_clusters.npy")[r], (M @ R).toarray(), uc)
        parts = np.array_split(who, max(1, len(who) // 400))
        out = parallel.run([(ranks, (u, target, seen, weights, args)) for u in parts])
        return {m: np.concatenate([o[m] for o in out]) for m in out[0]}, uc

    # Validation: choose the blend weights and the number of user clusters on 3000 users.
    R1 = mat(train)
    who = np.sort(np.random.default_rng(SEED).choice(n_u, 3000, replace=False))
    tune, best_k = [], (-1, None)
    for k in (10, 30):
        res, _ = evaluate(R1, vt, who, k, (0.1, 0.3, 0.5) if k == 10 else (), R1)
        for m, q in res.items():
            if "w=" in m or m == "User clusters":
                h, n = rec.metrics(q)
                tune.append({"method": m if "w=" in m else f"User clusters, k={k}", "hr10": h.mean(), "ndcg10": n.mean()})
        best_k = max(best_k, (tune[[t["method"] for t in tune].index(f"User clusters, k={k}")]["ndcg10"], k))
    tune = pd.DataFrame(tune)
    save_table(tune, "p09_validation")
    pick = lambda s: float(tune[tune["method"].str.startswith(s)].sort_values("ndcg10")["method"].iloc[-1].split("=")[1])
    wp, wi = pick("Content + popularity"), pick("Item CF + content")

    # Test: training and validation likes are known, the last like is ranked against all other items.
    R2 = mat(pd.concat([train, val]))
    res, uc = evaluate(R2, tt, np.arange(n_u), best_k[1], sorted({wp, wi}), R2)
    keep = METHODS + [f"Content + popularity, w={wp}", f"Item CF + content, w={wi}"]
    N = {m: rec.metrics(res[m]) for m in keep}
    draws = np.random.default_rng(SEED).multinomial(n_u, np.full(n_u, 1 / n_u), size=1000) / n_u
    boot = {m: draws @ N[m][1] for m in keep}
    p = {m: sig.two_sided_p(boot[m] - boot["Popularity"]) for m in keep if m != "Popularity"}
    adj = dict(zip(p, sig.holm(list(p.values()))))
    save_table(pd.DataFrame([{"method": m, "hr10": N[m][0].mean(), "ndcg10": N[m][1].mean(),
                              "ndcg_low": np.quantile(boot[m], 0.025), "ndcg_high": np.quantile(boot[m], 0.975),
                              "median_rank": np.median(res[m]), "p_vs_popularity_holm": adj.get(m, np.nan)}
                             for m in keep]).sort_values("ndcg10", ascending=False), "p09_recommenders", 5)
    n_seen = np.asarray(R2.sum(1)).ravel()
    bins = pd.cut(n_seen, [0, 5, 10, 25, 100, 1e9], labels=["4-5", "6-10", "11-25", "26-100", "over 100"])
    seg = pd.DataFrame({m: N[m][1] for m in ("Popularity", "Content (SVD)", "User clusters", "Item-based CF")}).groupby(bins, observed=True)
    save_table(seg.mean().assign(users=seg.size()).rename_axis("likes").reset_index(), "p09_by_activity", 5)

    # Final function: recommendations restricted by predicted diet and calorie level.
    code = fill_diet(df)
    np.save(PROCESSED / "diet_code.npy", code)
    save_table(pd.DataFrame({"source": np.where(df["diet"].notna(), "author tag", "hybrid prediction"),
                             "diet": [tasks.DIETS[c] for c in code]}).value_counts().reset_index(name="recipes"), "p09_diet_sources")
    level = tasks.target(df, "calorie", tasks.tertiles(df.loc[df["split"] == "train", "calories"]))
    pop = np.asarray(R2.sum(0)).ravel()
    R = rec.Recommender(df.iloc[r], E, code[r], level[r], pop, weight=wp)
    joblib.dump(R, PROCESSED / "recommender.joblib")
    demo, names = [], df.set_index("id")["name"]
    for u, diet, cal in [(11, "vegan", "low"), (57, "vegetarian", "medium"), (203, "any", None)]:
        liked = items[R2[u].indices]
        t = R.recommend(liked, diet, cal, 5)
        demo.append(t.assign(user=u, asked=f"{diet}, {cal or 'any'} calories", liked=names[liked[-1]]))
    save_table(pd.concat(demo)[["user", "liked", "asked", "name", "calories", "diet", "similarity"]], "p09_examples", 2)

    q = pd.DataFrame([{"method": m, "ndcg": N[m][1].mean(), "lo": np.quantile(boot[m], 0.025), "hi": np.quantile(boot[m], 0.975)}
                      for m in keep]).sort_values("ndcg")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(q["method"], q["ndcg"], color="#2a6fbb", xerr=[q["ndcg"] - q["lo"], q["hi"] - q["ndcg"]],
            error_kw={"ecolor": "#1f2933", "lw": 1})
    ax.set(title="NDCG@10 on the last like, ranking over all recipes", xlabel="NDCG@10 (95% bootstrap interval)")
    save_figure(fig, "p09_recommenders")
