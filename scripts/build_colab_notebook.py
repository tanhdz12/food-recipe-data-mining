"""Build colab/food_recipe_data_mining.ipynb from src/ and scripts/, so the notebook and the project share one code base.

Every file of src/ becomes one %%writefile cell, placed in the first phase that needs it. Every phase script is
split into cells at its blank lines, and the body under `if __name__ == "__main__"` runs at the top level.
The outputs of the existing notebook are kept for cells whose code did not change.
"""
import ast
import json
import re
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "colab" / "food_recipe_data_mining.ipynb"

# (heading, scripts, titles of the cells after the imports)
PHASES = [
    ("Phase 0. Download the data", [("download_data", None)]),
    ("Phase 1. Selection and cleaning", [("phase01_selection", [
        "Load the recipes and describe every attribute", "Clean, label, group and split",
        "Save the cleaning tables and the recipes", "Load Epicurious, the external test source"])]),
    ("Phase 2. Preprocessing and integration", [
        ("phase02_preprocessing", ["Keep likes and apply the 5-core filter", "Write the blind audit sheet"]),
        ("phase02_usda", ["Match ingredients to USDA foods and build nutrient features"])]),
    ("Phase 3. Descriptive statistics", [("phase03_statistics", [
        "Mean, variance, covariance, correlation", "Plot the correlation matrix",
        "Atwater check: rebuild calories from macronutrients", "Calorie cuts and distributions"])]),
    ("Phase 4. Transformation", [("phase04_transformation", [
        "Settings: feature blocks and scalers", "Function: score one text representation",
        "Function: score one scaling with four distances", "Run the comparison"])]),
    ("Phase 5a. Feature selection", [("phase05a_feature_selection", [
        "Settings: candidate columns", "Function: cross-validated logistic regression",
        "Function: filter methods", "Function: wrapper search", "Function: Lasso path",
        "Function: random forest importance", "Load a training sample", "Variance filter", "Laplacian score",
        "Run filter, wrapper and embedded methods", "Plot the wrapper search and the importances"])]),
    ("Phase 5b. PCA and SVD", [("phase05b_pca_svd", [
        "PCA in five steps on the numeric attributes", "Plot PCA", "Truncated SVD of the ingredient matrix"])]),
    ("Phase 6. Clustering", [("phase06_clustering", [
        "Settings: sample size and values of k", "Function: unit-length rows", "Function: K-means for one k",
        "Function: choose eps for DBSCAN", "Function: run one algorithm", "Load the two views of the recipes",
        "Choose k", "Compare K-means, AHC, DBSCAN and SOM", "Anomalies: DBSCAN noise against the z-score rule",
        "Cluster all recipes for the recommender", "Plot the choice of k", "Plot the dendrograms and the SOM"])]),
    ("Phase 7. Classification", [("phase07_classification", [
        "Settings: sample size and distances", "Function: fit one model on one fold", "Function: k-NN on one fold",
        "Function: Experiment A, the nutrition ceiling", "Function: one point of a learning curve",
        "Function: information gain and Gini", "Run 5-fold cross-validation (the slowest cell)",
        "Score the folds and pick the best k-NN", "Compare the models with corrected tests",
        "Information gain of single ingredients", "Learning curves", "Plot the learning curves",
        "Plot confusion matrices and ROC curves"])]),
    ("Phase 8. Ensembles and the hybrid", [("phase08_ensemble", [
        "Settings: ensemble sizes", "Function: grow trees on bootstrap samples",
        "Function: measured error against the formula", "Function: one model on one fold", "Load the training rows",
        "Bagging and random forest", "Voting", "Hybrid of the rule and a classifier", "Plot the ensembles"])]),
    ("Phase 9. Recommendation", [("phase09_recommendation", [
        "Settings: methods", "Function: scores of every method", "Function: rank of the held-out recipe",
        "Function: fill in missing diet labels", "Load the likes and the recipe vectors", "Function: evaluate one setting",
        "Validation: choose the blend weights", "Test: rank the last like of every user",
        "Recommend with diet and calorie filters", "Plot the recommenders"])]),
    ("Phase 10. Final evaluation", [
        ("phase10_ablation", ["Function: remove one feature block", "Run the ablation"]),
        ("phase10_evaluation", [
            "Settings: final models", "Function: refit on all training rows", "Function: nutrition ceiling",
            "Fit the final models", "Collect predictions and add the hybrid", "Scores with bootstrap intervals",
            "Planned tests with Holm correction", "Error analysis", "Manual audit", "Plot the final results"])]),
]

# Descriptions that differ from the docstrings.
ABOUT = {"demo": "One recipe in; diet, calorie level and similar recipes out.",
         "significance": "Corrected t-test, McNemar test, bootstrap intervals and Holm correction.",
         "phase02_preprocessing": "K-core interactions and the blind audit sheet."}

INTRO = """# Food recipe data mining

Machine Learning and Data Mining 2. The notebook follows the KDD process, phases 0 to 10.

1. Run the cells from top to bottom (Runtime > Run all). A GPU is not needed.
2. Cells that start with `%%writefile` save an algorithm to a file in `src/`. Run them before the cells below them. After you edit one, restart the session, then run the setup cell, the edited cell and the phase again.
3. After a restart, every finished phase is still on disk, so you can continue from the next phase. When Colab deletes the machine, the files are gone. Download the results before that."""

SETUP = '''import os
import sys
from pathlib import Path

ROOT = (Path("/content") if Path("/content").is_dir() else Path.cwd()).resolve()
ROOT = ROOT if ROOT.name == "food_dm_ml2_work" else ROOT / "food_dm_ml2_work"      # own folder, never the project itself
for name in ("src", "tests", "audit"):
    (ROOT / name).mkdir(parents=True, exist_ok=True)
(ROOT / "src" / "__init__.py").touch()
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

os.environ["PYTHONPATH"] = str(ROOT)                                      # worker processes import src/ too
os.environ.setdefault("FOOD_JOBS", str(min(6, os.cpu_count() or 2)))      # number of worker processes
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
print("project folder:", ROOT.name, "| worker processes:", os.environ["FOOD_JOBS"])'''

# Other versions of scikit-learn build other folds from the same seed, so the scores would differ from the report.
INSTALL = '''%pip install -q --disable-pip-version-check {pin}'''

VERSIONS = '''import matplotlib
import numpy
import pandas
import scipy
import sklearn

for m in (numpy, pandas, scipy, sklearn, matplotlib):
    print(m.__name__, m.__version__)'''

GO_TO_FOLDER = '''import os
import sys
from pathlib import Path

if Path.cwd().name != "food_dm_ml2_work":      # new session: go to the folder of the earlier run
    os.chdir("/content/food_dm_ml2_work" if Path("/content").is_dir() else "food_dm_ml2_work")
    sys.path.insert(0, os.getcwd())
from src import demo'''

FORM = '''ingredients = "salt, duck, chicken"  #@param {type:"string"}
minutes = 30  #@param {type:"integer"}
steps = 9  #@param {type:"integer"}
diet = "any"  #@param ["any", "vegetarian", "vegan"]
calories = "any"  #@param ["any", "low", "medium", "high"]

''' + GO_TO_FOLDER + '''

table = demo.run(ingredients, minutes, steps, diet, calories)
if table is not None:
    display(table)'''

DEMO = GO_TO_FOLDER + '''

demo.interactive(display)'''

DEMO_TEXT = """## Try your own recipe

There are two ways. Change the five values at the top of the next cell and run it: ingredients in English, separated by commas, cooking time in minutes, number of steps, and the diet and calorie level wanted for the similar recipes.

Or run the last cell and type your answers in the input box. The box is under the cell on Colab and at the top of the window in VS Code. Enter alone takes the value in brackets. Leave the ingredients empty to stop.

The output is the predicted diet, the predicted calorie level and five similar recipes. After one full run of the notebook, both cells also work on their own in a new session."""

SAVE = '''import shutil

archive = shutil.make_archive(str(ROOT.parent / "food_dm_ml2_results"), "zip", ROOT, "reports")
print("saved", Path(archive).name, "next to the project folder")
try:
    from google.colab import files
    files.download(archive)
except ImportError:
    print("not on Colab: open the zip file from disk")'''


def split_cells(src):
    """Flatten the main block, then cut at blank lines that are outside every statement."""
    main = next((n for n in ast.parse(src).body if isinstance(n, ast.If) and "__name__" in ast.unparse(n.test)), None)
    lines = src.split("\n")
    if main:
        lines = lines[:main.lineno - 1] + [""] + textwrap.dedent("\n".join(lines[main.lineno:])).split("\n")
    inside = set()
    for n in ast.parse("\n".join(lines)).body:
        inside |= set(range(n.lineno, n.end_lineno + 1))
    cells, cur = [], []
    for i, line in enumerate([*lines, ""], 1):
        if line.strip() or i in inside:
            cur.append(line)
        elif cur:
            cells.append("\n".join(cur))
            cur = []
    return cells


def for_notebook(src):
    """Replace the few lines that only make sense in a script."""
    src = re.sub(r"^(import sys|from pathlib import Path|sys\.path\.insert.*|sys\.stdout\.reconfigure.*)\n", "", src, flags=re.M)
    src = re.sub(r"^print\(.*sys\.argv.*\n", "", src, flags=re.M)
    src = src.replace("Path(__file__).resolve().parents[1]", "ROOT").replace("  # noqa: F401", "")
    return re.sub(r"  # noqa: E402.*", "", src)


def script_cells(name, titles):
    """Return the docstring of the script and its (title, code) cells."""
    src = (ROOT / "scripts" / f"{name}.py").read_text(encoding="utf-8")
    doc = " ".join(ast.get_docstring(ast.parse(src)).split())
    body = ast.parse(src).body
    src = "\n".join(src.split("\n")[body[0].end_lineno:]).lstrip("\n")
    if name == "download_data":
        src = "from pathlib import Path\n" + for_notebook(src)
    else:
        src = for_notebook(src)
    cells = split_cells(src)
    k = 0
    while k < len(cells) and all(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.parse(cells[k]).body):
        k += 1
    head, rest = "\n".join(cells[:k]), cells[k:]
    if titles is None:
        return doc, [("Download and unzip (about 235 MB)", "\n\n".join([head, *rest]))]
    assert len(titles) == len(rest), f"{name}: {len(titles)} titles for {len(rest)} cells"
    return doc, [("Imports", head), *zip(titles, rest)]


def report_module():
    """src/report.py with output for a notebook: tables as HTML, figures shown under the cell."""
    s = (ROOT / "src" / "report.py").read_text(encoding="utf-8")
    for old, new in [("import sys\n\nimport matplotlib\n", "import matplotlib\n"),
                     ("import matplotlib.pyplot as plt\n", "import matplotlib.pyplot as plt\nfrom IPython.display import Image, display\n"),
                     ('sys.stdout.reconfigure(encoding="utf-8")\n', ""),
                     ("""    print(f"\\n[{name}]\\n{df.to_string(index=False, max_rows=40, float_format=lambda v: f'{v:.{digits}f}')}")\n""",
                      '    print(f"[{name}]")\n    display(df.reset_index(drop=True).round(digits))\n'),
                     ('    print("figure:", name)\n',
                      '    display(Image(filename=str(FIGURES / f"{name}.png"), width=1000))\n')]:
        assert s.count(old) == 1, old
        s = s.replace(old, new)
    return s


def needed(code):
    """Modules of src/ imported by a piece of code."""
    out = []
    for n in ast.walk(ast.parse(code)):
        if isinstance(n, ast.ImportFrom):
            if n.module == "src" or (n.level and not n.module):
                out += [a.name for a in n.names]
            elif n.level or (n.module or "").startswith("src."):
                out.append(n.module.removeprefix("src."))
    return out


def build():
    cells, written = [], set()
    old = json.loads(OUT.read_text(encoding="utf-8"))["cells"] if OUT.exists() else []
    done = {"".join(c["source"]): c for c in old if c["cell_type"] == "code"}

    def add(kind, text):
        c = {"cell_type": kind, "id": f"cell-{len(cells):03d}", "metadata": {}, "source": text.strip("\n").splitlines(True)}
        if kind == "code":
            prev = done.get("".join(c["source"]), {})
            c |= {"execution_count": prev.get("execution_count"), "outputs": prev.get("outputs", [])}
        cells.append(c)

    def module(name):
        if name in written:
            return
        written.add(name)
        s = report_module() if name == "report" else (ROOT / "src" / f"{name}.py").read_text(encoding="utf-8")
        for m in needed(s):
            module(m)
        about = re.sub(r"^Phases? [^.]*[.] ", "", ast.get_docstring(ast.parse(s)).split("\n")[0])
        add("markdown", f"`src/{name}.py`: {ABOUT.get(name, about)}")
        add("code", f"%%writefile src/{name}.py\n{s}")

    add("markdown", INTRO)
    add("markdown", "## Setup")
    add("code", f"#@title Create the project folder\n{SETUP}")
    pin = next(x for x in (ROOT / "requirements.txt").read_text().split() if x.startswith("scikit-learn=="))
    add("code", "#@title Install the scikit-learn version of the report (it decides the cross-validation folds)\n" + INSTALL.format(pin=pin))
    add("code", f"#@title Show the library versions\n{VERSIONS}")
    for heading, scripts in PHASES:
        add("markdown", f"## {heading}")
        if heading.startswith("Phase 10"):
            add("code", "%%writefile audit/lexicon.sha256\n" + (ROOT / "audit" / "lexicon.sha256").read_text().strip())
        for name, titles in scripts:
            doc, parts = script_cells(name, titles)
            add("markdown", ABOUT.get(name, re.sub(r"^Phase [^.]*[.] ", "", doc)))
            for m in needed(parts[0][1]) + (["distances"] if name == "phase04_transformation" else []):
                module(m)
            for title, code in parts:
                add("code", f"#@title {title}\n{code}")
    add("markdown", "## Unit tests\n\nThey compare the hand-written algorithms with SciPy and scikit-learn and check the prepared data.")
    for p in sorted((ROOT / "tests").glob("*.py")):
        add("code", f"%%writefile tests/{p.name}\n{p.read_text(encoding='utf-8')}")
    add("code", "#@title Run the tests\n!python -m pytest -q tests")
    add("markdown", "## Download the results\n\nThe zip file holds every table (`reports/results`) and figure (`reports/figures`).")
    add("code", f"#@title Zip and download\n{SAVE}")
    add("markdown", DEMO_TEXT)
    module("demo")
    add("code", f"#@title Fill in your recipe here, then run this cell\n{FORM}")
    add("code", f"#@title Type your own recipe here (run this cell)\n{DEMO}")

    left = {p.stem for p in (ROOT / "src").glob("*.py")} - written - {"__init__"}
    print("modules used only by the tests:", sorted(left))
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"colab": {"provenance": [], "toc_visible": True}, "language_info": {"name": "python"},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"}}}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{OUT.name}: {sum(c['cell_type'] == 'code' for c in cells)} code cells, {OUT.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    build()
