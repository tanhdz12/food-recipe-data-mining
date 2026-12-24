"""Phase 10. Ablation: remove one feature block at a time. Uses training folds only, never the test set."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import parallel
import pandas as pd
from sklearn.svm import LinearSVC

from src import tasks
from src.config import SEED
from src.features import RecipeFeatures
from src.models import BLOCKS
from src.report import save_table


def ablation(task, blocks, d, y, a, b):
    f = RecipeFeatures(blocks).fit(d.iloc[a])
    m = LinearSVC(C=0.1, class_weight="balanced", random_state=SEED).fit(f.transform(d.iloc[a]), y[a])
    return tasks.macro_f1(y[b], m.predict(f.transform(d.iloc[b])))


if __name__ == "__main__":
    df = tasks.load()
    tr = df[df["split"] == "train"]
    cuts, keys, jobs = tasks.tertiles(tr["calories"]), [], []
    for task in ("diet", "calorie"):
        d = tasks.sample_groups(tasks.rows(tr, task), 60000)
        y = tasks.target(d, task, cuts)
        F = tasks.folds(y, d["group"], 3)
        for drop in (None, *BLOCKS[task]):
            for a, b in F:
                keys.append((task, drop or "nothing"))
                jobs.append((ablation, (task, tuple(x for x in BLOCKS[task] if x != drop), d, y, a, b)))
    t = pd.DataFrame(keys, columns=["task", "removed"]).assign(macro_f1=parallel.run(jobs))
    t = t.groupby(["task", "removed"], sort=False)["macro_f1"].agg(["mean", "std"]).reset_index()
    t["change"] = t["mean"] - t.groupby("task")["mean"].transform("first")
    save_table(t, "p10_ablation")
