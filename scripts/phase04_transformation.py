"""Phase 4. Compare representations, scalings and distances with a k-NN and a linear model (grouped CV)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import parallel  # noqa: E402  (sets the BLAS thread count before numpy loads)
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from src import tasks
from src.config import NUMERIC
from src.features import RecipeFeatures
from src.report import save_table
from src.scaling import Log1p, MinMax, ZScore

BLOCKS = [("bag",), ("tfidf",), ("bag", "tfidf"), ("bag", "tfidf", "rule"), ("bag", "tfidf", "rule", "usda"),
          ("bag", "tfidf", "rule", "usda", "size")]
SCALERS = {"none": [], "min-max": [MinMax], "z-score": [ZScore], "log + min-max": [Log1p, MinMax],
           "log + z-score": [Log1p, ZScore]}


def representation(task, blocks, d, y, F):
    s = []
    for a, b in F:
        f = RecipeFeatures(blocks).fit(d.iloc[a])
        Xa = f.transform(d.iloc[a])
        m = LogisticRegression(C=1.0, max_iter=400, class_weight="balanced").fit(Xa, y[a])
        s.append(tasks.macro_f1(y[b], m.predict(f.transform(d.iloc[b]))))
    return {"task": task, "blocks": " + ".join(blocks), "features": Xa.shape[1],
            "macro_f1": pd.Series(s).mean(), "std": pd.Series(s).std()}


def scaling(name, X, y, F):
    """k-NN with k = 10 on the ten numeric columns, one row of the scaling table."""
    row = {"scaling": name}
    for metric in ("euclidean", "manhattan", "chebyshev", "cosine"):
        s = []
        for a, b in F:
            A, B = X[a], X[b]
            for t in (c() for c in SCALERS[name]):
                A = t.fit(A).transform(A)
                B = t.transform(B)
            s.append(tasks.macro_f1(y[b], KNeighborsClassifier(10, metric=metric).fit(A, y[a]).predict(B)))
        row[metric] = pd.Series(s).mean()
    return row


if __name__ == "__main__":
    df = tasks.load()
    tr = df[df["split"] == "train"]
    cuts = tasks.tertiles(tr["calories"])
    jobs = []
    for task in ("diet", "calorie"):
        d = tasks.sample_groups(tasks.rows(tr, task), 12000)
        y = tasks.target(d, task, cuts)
        F = tasks.folds(y, d["group"])
        jobs += [(representation, (task, b, d, y, F)) for b in BLOCKS]
        if task == "diet":
            jobs += [(scaling, (n, d[NUMERIC].to_numpy(float), y, F)) for n in SCALERS]
    out = parallel.run(jobs)
    save_table(pd.DataFrame([r for r in out if "blocks" in r]), "p04_representations")
    save_table(pd.DataFrame([r for r in out if "scaling" in r]), "p04_scaling_distance")
