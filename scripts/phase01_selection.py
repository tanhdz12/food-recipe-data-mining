"""Phase 1. Select the sources, describe attribute types, clean, label, group and split the recipes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ast

import pandas as pd

from src import data
from src.config import NUMERIC, PROCESSED, RAW, RESULTS
from src.report import save_table

raw = data.load_raw_recipes()
types = {"name": "document (text)", "description": "document (text)", "steps": "document (text)",
         "ingredients": "set of categorical values", "tags": "set of categorical values",
         "id": "categorical (identifier)", "contributor_id": "categorical (identifier)", "submitted": "date",
         "minutes": "numerical, discrete", "n_steps": "numerical, discrete", "n_ingredients": "numerical, discrete"}
profile = pd.DataFrame([{"attribute": c, "type": types.get(c, "numerical, continuous"),
                         "missing": int(raw[c].isna().sum()), "distinct": int(raw[c].nunique()),
                         "min": raw[c].min() if c in NUMERIC else None, "max": raw[c].max() if c in NUMERIC else None}
                        for c in raw.columns])
save_table(profile, "p01_attributes")

df, log = data.clean(raw)
df["diet"] = [data.diet_from_tags(set(ast.literal_eval(t))) for t in df["tags"]]
df["group"] = data.make_groups(df)
df["split"] = data.group_split(df["group"].to_numpy())
flags = data.zscore_outliers(df)
df["outlier"] = flags.any(axis=1)
df = df.drop(columns=["tags", "steps", "description", "contributor_id", "name_key", "ing_key"])

save_table(log, "p02_cleaning")
save_table(flags.sum().rename("rows_with_abs_z_over_3").rename_axis("feature").reset_index(), "p02_outliers")
save_table(pd.crosstab(df["diet"].fillna("unlabelled"), df["split"], margins=True).reset_index(), "p01_labels")
df.to_pickle(PROCESSED / "recipes.pkl")

tr = df[df["split"] == "train"]
vocab = set(tr["ingredients"].explode().value_counts().loc[lambda s: s >= 5].index)
epi = data.load_epicurious(vocab)
epi.to_pickle(PROCESSED / "epicurious.pkl")
save_table(epi["diet"].fillna("unlabelled").value_counts().rename_axis("diet").reset_index(name="recipes"),
           "p01_epicurious_labels")
print("groups shared by train and test:", len(set(tr["group"]) & set(df.loc[df["split"] == "test", "group"])))
