"""Phase 2. Integration: build the ingredient to USDA table and the per-recipe nutrient features."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from src import data, usda
from src.config import AUDIT, MIN_DF, PROCESSED
from src.report import save_table

df = data.load_recipes()
foods = usda.load_foods()
m = usda.Matcher(foods)
freq = df.loc[df["split"] == "train", "ingredients"].explode().value_counts()
freq = freq[freq >= MIN_DF]
rows = [(p, c, *m.match(p)) for p, c in freq.items()]
t = pd.DataFrame(rows, columns=["phrase", "count", "row", "level"])
cover = t.groupby("level")["count"].agg(["size", "sum"]).rename(columns={"size": "phrases", "sum": "uses"})
cover["share_of_uses"] = cover["uses"] / freq.sum()
save_table(cover.reset_index(), "p02_usda_match")
t = t.dropna(subset=["row"]).astype({"row": int})
t = pd.concat([t.reset_index(drop=True), foods.iloc[t["row"]].reset_index(drop=True)], axis=1).drop(columns="row")
t.to_csv(AUDIT / "usda_matches.csv", index=False)
X, c = usda.recipe_features(df["ingredients"].tolist(), t.set_index("phrase"))
out = pd.DataFrame(X, columns=usda.FEATURES).assign(usda_coverage=c)
out.to_pickle(PROCESSED / "usda_features.pkl")
print("mean share of ingredients matched per recipe:", round(c.mean(), 4))
print(t[["phrase", "level", "description"]].iloc[:int(sys.argv[1]) if len(sys.argv) > 1 else 0].to_string())
