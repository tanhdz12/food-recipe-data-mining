# Food recipe data mining

Course project for Machine Learning and Data Mining 2. Given the ingredients of a recipe, it predicts the diet (vegan, vegetarian or meat) and the calorie level (low, medium or high), and it finds similar recipes. The data are 230,233 cleaned recipes from Food.com. The work follows the KDD process: selection, preprocessing, transformation, data mining and evaluation.

- Report: [reports/REPORT.md](reports/REPORT.md)
- Research questions, hypotheses and rules fixed in advance: [docs/PROTOCOL.md](docs/PROTOCOL.md)
- Notebook with all code, tables and figures: [colab/food_recipe_data_mining.ipynb](colab/food_recipe_data_mining.ipynb)

## Example

Input: `tofu, rice, soy sauce`, 20 minutes, 5 steps, similar recipes that are vegan and low in calories.

```
Predicted diet: vegan
Predicted calorie level: medium {'low': '39%', 'medium': '45%', 'high': '16%'}

                                  name  calories   diet  similarity
             toshiko s broccoli salad      62.1  vegan        0.84
    japanese style sesame green beans     103.8  vegan        0.64
      asian sesame roasted green beans      82.9  vegan        0.63
```

The table is cut to three of the five rows.

## Results

Macro F1 on the Food.com test set, which was held out from training:

| Task | Best model | Macro F1 | Comparison |
|---|---|---|---|
| Diet (3 classes) | Random forest with a rule for meat | 0.8563 | 0.8498 for the ingredient rule alone |
| Vegan or not | Random forest | 0.8475 | 0.8435 for the ingredient rule alone |
| Calorie level (3 classes) | Logistic regression | 0.5585 | 0.3352 for random guessing |

- On Epicurious, a site not used for training, the diet model scores 0.925 and the rule 0.926. Learning adds nothing there.
- Food.com gives no ingredient quantities, which limits the calorie prediction. With the nutrition columns visible the score is 0.964.
- The best recommender puts the held-out recipe in its top 10 for 2.6% of the users, against 2.4% for popularity alone.

![Final results](reports/figures/p10_final.png)

## Set up and run after cloning

You need Git, Python 3.11 and about 2 GB of free disk space. Other Python versions have not been tested.

### 1. Clone the repository

```
git clone https://github.com/tanhdz12/food-recipe-data-mining.git
cd food-recipe-data-mining
```

### 2. Install the libraries

Windows (PowerShell):

```
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell refuses to run the activation script, use Command Prompt and `.venv\Scripts\activate.bat`.

macOS or Linux:

```
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Keep the versions in `requirements.txt`. Other versions of scikit-learn build other cross-validation folds, so the scores would differ from the report.

### 3. Get the data

The four files below come with the repository (about 190 MB), so there is nothing to download. `python main.py` unzips them in phase 0. Do not unzip or rename them by hand. If one is missing, phase 0 downloads it from its source, and no account is needed.

```
data/downloads/RAW_recipes.csv.zip
data/downloads/RAW_interactions.csv.zip
data/downloads/full_format_recipes.json.zip
data/downloads/usda_sr_legacy.zip
```

### 4. Run the project

```
python main.py            # unzip the data and run all phases
python main.py --test     # unit tests
python main.py --only 7   # one phase
python main.py --from 5a  # one phase and everything after it
```

Each phase uses files written by earlier phases, so the first run must start from the beginning. The tables go to `reports/results` and the figures to `reports/figures`.

To read the results without running anything, open [reports/REPORT.md](reports/REPORT.md) or the notebook, which is stored with its outputs.

## Try your own recipe

After phases 1 to 9 have run:

```
python scripts/try_recipe.py                                 # asks for the inputs
python scripts/try_recipe.py "chicken breast, rice, onion"   # or give the ingredients here
python scripts/try_recipe.py "tofu, rice" --minutes 20 --steps 5 --diet vegan --calories low
```

In the notebook, change the five values at the top of the cell "Fill in your recipe here, then run this cell" and run it. Ingredients must be in English and separated by commas.

The demo uses logistic regression, which trains in about a minute on the first run. The final diet model of the report is a random forest combined with the rule. The code is in `src/demo.py`.

The predictions are not safe for allergies or strict diets: precision for vegan is 0.62 on Food.com.

## Google Colab

Upload [colab/food_recipe_data_mining.ipynb](colab/food_recipe_data_mining.ipynb) at colab.research.google.com (File > Upload notebook) and run the cells from top to bottom. The notebook contains all the code and downloads the data itself. It is stored with the outputs of a full run. After a change in `src/` or `scripts/`, rebuild it with `python scripts/build_colab_notebook.py`.

## Phases

| Phase | Script | Content |
|---|---|---|
| 0 | `download_data.py` | public data from Kaggle and USDA |
| 1 | `phase01_selection.py` | attribute types, cleaning, labels, grouped split |
| 2 | `phase02_preprocessing.py`, `phase02_usda.py` | 5-core, audit sheet, USDA integration |
| 3 | `phase03_statistics.py` | mean, variance, covariance, correlation, Atwater |
| 4 | `phase04_transformation.py` | bag, TF-IDF, scaling, four distances |
| 5a | `phase05a_feature_selection.py` | variance, Laplacian score, forward, backward, Lasso, forest |
| 5b | `phase05b_pca_svd.py` | PCA in five steps, truncated SVD |
| 6 | `phase06_clustering.py` | K-means, AHC, DBSCAN, SOM, internal and external indices |
| 7 | `phase07_classification.py` | k-NN, Perceptron, SVM, trees, ROC |
| 8 | `phase08_ensemble.py` | error formula, bagging, forest, voting, hybrid |
| 9 | `phase09_recommendation.py` | content, clusters, CF, HR@10, NDCG@10 |
| 10 | `phase10_ablation.py`, `phase10_evaluation.py` | test set, Epicurious, tests, error analysis |

## Folders

| Folder | Content |
|---|---|
| `src/` | algorithms and shared code |
| `scripts/` | one script per phase, the demo, the notebook builder |
| `tests/` | 49 unit tests, checked against SciPy and scikit-learn |
| `colab/` | the notebook with all code, tables and figures |
| `docs/` | study protocol |
| `reports/` | report, 53 result tables, 11 figures |
| `audit/` | sheet for the manual label audit, USDA matches |
| `data/downloads/` | the four dataset files |
| `data/raw/`, `data/processed/` | created by the phases, not in the repository (about 1 GB) |

## Data sources

| Data | Source |
|---|---|
| Food.com recipes and interactions | [Kaggle, shuyangli94](https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions), Majumder et al. (2019) |
| Epicurious recipes | [Kaggle, hugodarwood](https://www.kaggle.com/datasets/hugodarwood/epirecipes) |
| USDA SR Legacy, April 2018 | [FoodData Central](https://fdc.nal.usda.gov/) |

The Food.com and Epicurious data belong to their original authors. Kaggle lists the first as "Data files © Original Authors" and the second as "Unknown". The copies here are for running this course project. `RAW_interactions.csv.zip` was compressed again to stay under GitHub's file size limit; the CSV inside is unchanged.

## Manual audit

No person has annotated the audit sheet yet, so the agreement between a person and the author tags is unknown.

To do it, open `audit/audit_sheet.csv` and write `vegan`, `vegetarian` or `meat` in the column `annotator_diet` for all 80 rows, judging from the name and ingredients. Do not look at `audit_key.csv`, which holds the labels, or at the columns `diet` and `note`, which are a draft that the code and the report do not use. Then run `python main.py --only 10`, which writes Cohen's kappa to `reports/results/p10_audit.csv`.
