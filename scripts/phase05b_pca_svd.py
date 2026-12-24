"""Phase 5b. PCA of the numeric attributes, truncated SVD of the ingredient matrix."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

from src import tasks
from src.config import NUMERIC, PROCESSED, SEED, SVD_COMPONENTS
from src.features import RecipeFeatures
from src.reduction import PCA5
from src.report import save_figure, save_table
from src.scaling import ZScore

df = tasks.load()
tr = df[(df["split"] == "train") & ~df["outlier"]]
Z = ZScore().fit_transform(np.log1p(tr[NUMERIC].to_numpy(float)))
p = PCA5(len(NUMERIC)).fit(Z)
Y, rows = p.transform(Z), []
for k in range(1, len(NUMERIC) + 1):
    back = Y[:, :k] @ p.V_[:, :k].T + p.mean_
    rows.append({"components": k, "eigenvalue": p.eigenvalues_[k - 1], "share": p.ratio_[k - 1],
                 "cumulative": p.ratio_[:k].sum(), "reconstruction_mse": ((Z - back) ** 2).mean()})
save_table(pd.DataFrame(rows), "p05b_pca")
print("p for 80%:", PCA5(0.8).fit(Z).p_, " p for 90%:", PCA5(0.9).fit(Z).p_)
load = pd.DataFrame(p.V_[:, :4], NUMERIC, ["PC1", "PC2", "PC3", "PC4"])
save_table(load.rename_axis("feature").reset_index(), "p05b_loadings", 3)

fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.2))
k = np.arange(1, len(NUMERIC) + 1)
ax[0].bar(k, p.ratio_, color="#2a6fbb", label="one component")
ax[0].plot(k, p.ratio_.cumsum(), color="#d9822b", marker="o", label="cumulative")
ax[0].axhline(0.9, color="#66727f", ls="--", lw=1)
ax[0].set(title="Variance explained by PCA", xlabel="component", ylabel="share of variance")
ax[0].legend()
s = np.random.default_rng(SEED).choice(np.flatnonzero(tr["diet"].notna().to_numpy()), 3000, replace=False)
for d, c in zip(tasks.DIETS, ("#2e8b6f", "#d9822b", "#b2476b")):
    q = s[(tr["diet"].to_numpy()[s] == d)]
    ax[1].scatter(Y[q, 0], Y[q, 1], s=5, alpha=0.45, color=c, label=d)
ax[1].set(title="Recipes on the first two components", xlabel="PC1", ylabel="PC2")
ax[1].legend(markerscale=3)
h = np.arange(len(NUMERIC))[::-1]
for c, off in enumerate((0.27, 0.0, -0.27)):
    ax[2].barh(h + off, p.V_[:, c], 0.26, label=f"PC{c + 1}")
ax[2].set_yticks(h, NUMERIC)
ax[2].set(title="Loadings", xlabel="weight in the component")
ax[2].legend(loc="lower right")
fig.tight_layout()
save_figure(fig, "p05b_pca")

# SVD of the binary ingredient matrix, X ≈ U Σ Vᵀ with 100 components, fitted on training rows.
train = df[df["split"] == "train"]
bag = RecipeFeatures(("bag",)).fit(train)
X = bag.transform(train)
svd = TruncatedSVD(SVD_COMPONENTS, n_iter=5, random_state=SEED).fit(X)
E = svd.transform(bag.transform(df)).astype("float32")
np.save(PROCESSED / "svd100.npy", E)
joblib.dump((bag, svd), PROCESSED / "svd_model.joblib")
names = np.array([n[4:] for n in bag.names()])
total = float(X.multiply(X).sum())
cum = (svd.singular_values_ ** 2).cumsum() / total
save_table(pd.DataFrame([{"rows": X.shape[0], "columns": X.shape[1], "density": X.nnz / np.prod(X.shape),
                          "components": c, "energy_kept": cum[c - 1]} for c in (10, 25, 50, 100)]), "p05b_svd")
save_table(pd.DataFrame([{"component": i + 1, "singular_value": svd.singular_values_[i],
                          "positive": ", ".join(names[np.argsort(-svd.components_[i])[:6]]),
                          "negative": ", ".join(names[np.argsort(svd.components_[i])[:6]])} for i in range(6)]),
           "p05b_svd_components", 2)
