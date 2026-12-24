"""Phase 6. K-means, AHC, DBSCAN and SOM on two views of the recipes, with internal and external indices."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import parallel
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

from src import cluster_metrics as cm
from src import clustering as cl
from src import tasks
from src.config import NUMERIC, PROCESSED, SEED
from src.report import save_figure, save_table
from src.scaling import Log1p, MinMax

N_SAMPLE = 3000            # AHC and the Dunn index need the full n × n distance matrix
KS = (2, 3, 4, 5, 6, 8, 10, 12, 15, 20)


def unit(E):
    n = np.linalg.norm(E, axis=1, keepdims=True)
    return E / np.where(n == 0, 1, n)


def k_curve(view, X, k):
    lab, _, sse = cl.kmeans(X, k, n_init=4, seed=SEED)
    other = [cl.kmeans(X, k, n_init=1, seed=s)[0] for s in (1, 2, 3)]
    return {"view": view, "k": k, "sse": sse, "davies_bouldin": cm.davies_bouldin(X, lab), "dunn": cm.dunn(X, lab),
            "stability_ari": np.mean([adjusted_rand_score(lab, o) for o in other])}


def eps_curve(X, min_pts):
    """Distance to the min_pts-th neighbour, sorted. The knee is the point farthest from the chord."""
    d = np.sort(NearestNeighbors(n_neighbors=min_pts).fit(X).kneighbors(X)[0][:, -1])
    x = np.linspace(0, 1, len(d))
    y = (d - d[0]) / (d[-1] - d[0])
    return d, float(d[np.argmax(x - y)])


def algorithm(view, name, X, k):
    if name == "K-means":
        lab = cl.kmeans(X, k, n_init=4, seed=SEED)[0]
    elif name.startswith("AHC"):
        Z = cl.ahc(X, name.split()[1])
        lab = cl.cut_tree(Z, k)
        return view, name, lab, Z
    elif name == "DBSCAN":
        lab = cl.dbscan(X, eps_curve(X, 10)[1], 10)
    else:                      # SOM: 100 neurons, then their weights are grouped into k clusters by AHC
        som = cl.SOM(10, 10, steps=40000, seed=SEED).fit(X)
        lab = cl.cut_tree(cl.ahc(som.W_, "complete"), k)[som.predict(X)]
        return view, name, lab, (som.u_matrix(), som.predict(X), som.quantization_error(X))
    return view, name, lab, None


if __name__ == "__main__":
    df = tasks.load()
    E = unit(np.load(PROCESSED / "svd100.npy").astype(float))
    is_tr = (df["split"] == "train").to_numpy()
    cuts = tasks.tertiles(df.loc[is_tr, "calories"])
    M = MinMax().fit_transform(Log1p().transform(df[NUMERIC]))
    pool = np.flatnonzero(is_tr & df["diet"].notna().to_numpy())
    s = np.random.default_rng(SEED).choice(pool, N_SAMPLE, replace=False)
    views = {"ingredients": E[s], "numeric": M[s]}
    diet, level = tasks.target(df.iloc[s], "diet"), tasks.target(df.iloc[s], "calorie", cuts)

    curve = pd.DataFrame(parallel.run([(k_curve, (v, X, k)) for v, X in views.items() for k in KS]))
    save_table(curve, "p06_kmeans_k")
    best = {v: int(q[q["k"] >= 3].sort_values("davies_bouldin")["k"].iloc[0]) for v, q in curve.groupby("view")}
    print("k with the lowest Davies-Bouldin index (k >= 3):", best)

    names = ["K-means", "AHC single", "AHC complete", "DBSCAN", "SOM"]
    res = parallel.run([(algorithm, (v, n, X, best[v])) for v, X in views.items() for n in names])
    rows, keep = [], {}
    for v, n, lab, extra in res:
        keep[v, n] = (lab, extra)
        X, ok = views[v], lab >= 0
        many = len(np.unique(lab[ok])) > 1
        row = {"view": v, "algorithm": n, "clusters": len(np.unique(lab[ok])), "noise": int((~ok).sum()),
               "largest_share": np.bincount(lab[ok]).max() / len(lab),
               "davies_bouldin": cm.davies_bouldin(X[ok], lab[ok]) if many else np.nan,
               "dunn": cm.dunn(X[ok], lab[ok]) if many else np.nan}
        for t, y in (("diet", diet), ("calorie", level)):
            row |= {f"{t}_{m}": x for m, x in cm.external(y[ok], lab[ok]).items()}
        rows.append(row)
    base = {"view": "none", "algorithm": "one cluster", "clusters": 1, "noise": 0, "largest_share": 1.0}
    zero = np.zeros(N_SAMPLE, int)
    rows.append(base | {f"diet_{m}": x for m, x in cm.external(diet, zero).items()}
                | {f"calorie_{m}": x for m, x in cm.external(level, zero).items()})
    save_table(pd.DataFrame(rows), "p06_clustering", 3)

    # DBSCAN noise on the numeric view against the |z| > 3 rule.
    lab = keep["numeric", "DBSCAN"][0]
    z = df["outlier"].to_numpy()[s]
    save_table(pd.crosstab(pd.Series(np.where(lab < 0, "noise", "clustered"), name="dbscan"),
                           pd.Series(np.where(z, "abs_z_over_3", "inside"), name="z_rule")).reset_index(), "p06_anomaly")
    odd = df.iloc[s[(lab < 0)]].sort_values("calories", ascending=False)
    save_table(odd[["name", "calories", "minutes", "n_steps", "n_ingredients"]].head(10), "p06_anomaly_examples", 1)

    # K-means on every training recipe, used by the recommender in phase 9.
    k_rec = 20
    lab, W, _ = cl.kmeans(E[is_tr], k_rec, n_init=2, max_iter=50, seed=SEED)
    full = cl.assign(E, W)[0]
    np.save(PROCESSED / "recipe_clusters.npy", full)
    ing = df["ingredients"]
    f_all = ing.explode().value_counts(normalize=True)
    desc = []
    for c in range(k_rec):
        q = ing[(full == c) & is_tr].explode().value_counts(normalize=True)
        q = q[q > 0.005]
        d = df[(full == c) & is_tr]
        desc.append({"cluster": c, "recipes": len(d), "median_kcal": d["calories"].median(),
                     "meat_share": (d["diet"] == "meat").sum() / max(d["diet"].notna().sum(), 1),
                     "typical_ingredients": ", ".join((q / f_all[q.index]).mul(np.sqrt(q)).nlargest(6).index)})
    save_table(pd.DataFrame(desc), "p06_recipe_clusters", 2)

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for v, q in curve.groupby("view"):
        ax[0].plot(q["k"], q["sse"] / q["sse"].iloc[0], marker="o", label=v)
        ax[1].plot(q["k"], q["davies_bouldin"], marker="o", label=v)
        d, eps = eps_curve(views[v], 10)
        ax[2].plot(d, label=f"{v}, eps = {eps:.2f}")
    ax[0].set(title="K-means SSE", xlabel="k", ylabel="SSE relative to k = 2")
    ax[1].set(title="Davies-Bouldin (lower is better)", xlabel="k")
    ax[2].set(title="Distance to the 10th neighbour", xlabel="recipes, sorted")
    for a in ax:
        a.legend()
    fig.tight_layout()
    save_figure(fig, "p06_k_selection")

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for a, link in zip(ax, ("single", "complete")):
        dendrogram(keep["numeric", f"AHC {link}"][1], ax=a, truncate_mode="lastp", p=30, no_labels=True,
                   color_threshold=0, above_threshold_color="#2a6fbb")
        a.set(title=f"AHC, {link} linkage (last 30 merges)", ylabel="merge distance")
    U, bmu, qe = keep["numeric", "SOM"][1]
    im = ax[2].imshow(U, cmap="Blues")
    share = pd.Series(diet == 2).groupby(bmu).mean()
    for i, m in share.items():
        ax[2].text(i % 10, i // 10, f"{m:.0%}", ha="center", va="center", fontsize=6.5,
                   color="white" if U[i // 10, i % 10] > U.mean() + U.std() else "#1f2933")
    ax[2].grid(False)
    ax[2].set(title=f"SOM U-matrix, share of meat recipes (QE {qe:.2f})")
    fig.colorbar(im, ax=ax[2], shrink=0.8)
    save_figure(fig, "p06_ahc_som")
