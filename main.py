"""Run the study phase by phase.

    python main.py                 all phases (phase 0 downloads about 235 MB the first time)
    python main.py --only 6 7      some phases
    python main.py --from 5a       one phase and everything after it
    python main.py --test          unit tests only
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PHASES = [("0", "download", ["download_data.py"]),
          ("1", "selection and cleaning", ["phase01_selection.py"]),
          ("2", "K-core, audit sheet, USDA integration", ["phase02_preprocessing.py", "phase02_usda.py"]),
          ("3", "descriptive statistics", ["phase03_statistics.py"]),
          ("4", "transformation", ["phase04_transformation.py"]),
          ("5a", "feature selection", ["phase05a_feature_selection.py"]),
          ("5b", "PCA and SVD", ["phase05b_pca_svd.py"]),
          ("6", "clustering", ["phase06_clustering.py"]),
          ("7", "classification", ["phase07_classification.py"]),
          ("8", "ensemble and hybrid", ["phase08_ensemble.py"]),
          ("9", "recommendation", ["phase09_recommendation.py"]),
          ("10", "final evaluation", ["phase10_ablation.py", "phase10_evaluation.py"])]


def main():
    keys = [k for k, _, _ in PHASES]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=keys)
    ap.add_argument("--from", dest="start", choices=keys)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    if a.test:
        sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q"], cwd=ROOT))
    todo = a.only or keys[keys.index(a.start) if a.start else 0:]
    for key, name, scripts in PHASES:
        if key not in todo:
            continue
        print(f"\n=== Phase {key}: {name} ===", flush=True)
        t = time.time()
        for s in scripts:
            code = subprocess.call([sys.executable, str(ROOT / "scripts" / s)], cwd=ROOT)
            if code:
                sys.exit(f"{s} failed with exit code {code}")
        print(f"phase {key} took {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
