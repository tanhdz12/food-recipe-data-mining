"""Phase 3. Mean, variance, covariance, correlation and the Atwater check, on training rows."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import stats, tasks
from src.config import DAILY_VALUE, NUMERIC
from src.report import save_figure, save_table

df = tasks.load()
tr = df[(df["split"] == "train") & ~df["outlier"]]
X = tr[NUMERIC].to_numpy(float)
save_table(pd.DataFrame({"feature": NUMERIC, "mean": stats.mean(X), "median": np.median(X, 0),
                         "sample_variance": stats.variance(X), "std": np.sqrt(stats.variance(X)),
                         "min": X.min(0), "max": X.max(0)}), "p03_descriptive", 2)
C, R = stats.covariance_matrix(X), stats.correlation_matrix(X)
save_table(pd.DataFrame(C, NUMERIC, NUMERIC).rename_axis("feature").reset_index(), "p03_covariance", 2)
save_table(pd.DataFrame(R, NUMERIC, NUMERIC).rename_axis("feature").reset_index(), "p03_correlation", 3)

fig, ax = plt.subplots(figsize=(7.2, 6))
im = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(NUMERIC)), NUMERIC, rotation=45, ha="right")
ax.set_yticks(range(len(NUMERIC)), NUMERIC)
ax.grid(False)
for i in range(len(NUMERIC)):
    for j in range(len(NUMERIC)):
        ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if abs(R[i, j]) > 0.6 else "#1f2933")
fig.colorbar(im, shrink=0.8, label="Pearson correlation")
ax.set_title("Correlation of the numeric attributes")
save_figure(fig, "p03_correlation")

# Atwater: calories rebuilt from the macronutrient columns (% DV turned into grams).
g = {c: tr[c].to_numpy() / 100 * DAILY_VALUE[c] for c in ("fat_pdv", "carbs_pdv", "protein_pdv")}
G = np.column_stack(list(g.values()))
y = tr["calories"].to_numpy()
est = stats.atwater(g["fat_pdv"], g["carbs_pdv"], g["protein_pdv"])
coef, *_ = np.linalg.lstsq(np.c_[G, np.ones(len(G))], y, rcond=None)
save_table(pd.DataFrame([
    {"model": "Atwater 9-4-4", "fat": 9, "carb": 4, "protein": 4, "intercept": 0, "r2": stats.r2(y, est),
     "median_abs_error_kcal": np.median(np.abs(y - est))},
    {"model": "least squares", "fat": coef[0], "carb": coef[1], "protein": coef[2], "intercept": coef[3],
     "r2": stats.r2(y, np.c_[G, np.ones(len(G))] @ coef),
     "median_abs_error_kcal": np.median(np.abs(y - np.c_[G, np.ones(len(G))] @ coef))}]), "p03_atwater", 3)

cuts = tasks.tertiles(df.loc[df["split"] == "train", "calories"])
save_table(pd.DataFrame({"cut": ["low / medium", "medium / high"], "kcal": cuts}), "p03_calorie_cuts", 1)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
axes[0].hist(tr["calories"].clip(upper=2000), bins=80, color="#2a6fbb")
for c in cuts:
    axes[0].axvline(c, color="#d9822b", lw=1.5)
axes[0].set(title="Calories per serving, with tertile cuts", xlabel="kcal (clipped at 2000)", ylabel="recipes")
lab = tr[tr["diet"].notna()]
axes[1].boxplot([np.log10(lab.loc[lab["diet"] == d, "calories"]) for d in tasks.DIETS], showfliers=False,
                tick_labels=tasks.DIETS, medianprops={"color": "#d9822b"})
axes[1].set(title="Calories by diet label", ylabel="log10 kcal")
save_figure(fig, "p03_calories")
