"""Phase 2. K-core interactions and the blind audit sheet. USDA integration is in phase02_usda.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from src import data
from src.config import AUDIT, AUDIT_SIZE, K_CORE, PROCESSED, RAW, SEED
from src.report import save_table

df = data.load_recipes()
it = pd.read_csv(RAW / "RAW_interactions.csv", usecols=["user_id", "recipe_id", "date", "rating"])
steps = [("raw interactions", it)]
it = it[it["recipe_id"].isin(set(df["id"]))]
steps.append(("recipe kept in phase 1", it))
it = it[it["rating"] >= 4]                       # rating 0 is a review without stars, 1 to 3 is not a like
steps.append(("rating 4 or 5", it))
it = data.kcore(it)
steps.append((f"{K_CORE}-core", it))
save_table(pd.DataFrame([{"step": s, "interactions": len(d), "users": d["user_id"].nunique(),
                          "recipes": d["recipe_id"].nunique(),
                          "density": len(d) / d["user_id"].nunique() / d["recipe_id"].nunique()}
                         for s, d in steps]), "p02_kcore")
it.sort_values(["user_id", "date"], kind="stable").to_pickle(PROCESSED / "interactions.pkl")

sheet = AUDIT / "audit_sheet.csv"
if not sheet.exists():                           # never overwrite annotations
    tr = df[df["split"] == "train"].assign(label=lambda d: d["diet"].fillna("unlabelled"))
    s = pd.concat([g.sample(AUDIT_SIZE // 4, random_state=SEED) for _, g in tr.groupby("label")])
    s = s.sample(frac=1, random_state=SEED)
    pd.DataFrame({"id": s["id"], "name": s["name"], "ingredients": s["ingredients"].str.join("; "),
                  "diet": "", "note": "", "annotator_diet": ""}).to_csv(sheet, index=False, encoding="utf-8-sig")
    s[["id", "label"]].to_csv(AUDIT / "audit_key.csv", index=False)
    print("wrote", sheet)
