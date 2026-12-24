# Diet and calorie prediction, clustering and recommendation on Food.com recipes

Course: Machine Learning and Data Mining 2. All numbers come from the CSV files in `reports/results`, produced by `python main.py`.

## Abstract

This study follows the KDD process on 230,233 cleaned Food.com recipes. It predicts the calorie level and the diet of a recipe from its ingredients, looks for clusters, and recommends recipes to 15,985 users. On a held-out test set the best diet model, a random forest with a rule for meat, reaches a macro F1 of 0.856 (95% interval 0.850 to 0.863). A fixed ingredient rule reaches 0.850. The gain of 0.0065 is statistically significant but small, and it disappears on Epicurious, where the rule and the hybrid score 0.926 and 0.925. Calorie level is much harder: macro F1 is 0.559 from ingredients against 0.964 when the nutrition columns are visible. Clusters agree weakly with diet labels (NMI at most 0.124). A pure content-based recommender loses to popularity (NDCG@10 of 0.0004 against 0.0118), so that hypothesis is rejected.

## 1. Introduction

Recipe sites hold large collections in which diet labels are optional and often missing. In the cleaned Food.com data, 124,746 of 230,233 recipes (54%) carry no tag that tells whether they contain meat. A user who filters by "vegan" cannot see those recipes. The study asks what can be recovered from the ingredient list alone, using the methods of the course.

Six questions were fixed in `docs/PROTOCOL.md` before any model was trained: how well ingredients predict calories (RQ1), whether learning beats a fixed rule for diet (RQ2), whether the ensemble error formula describes real ensembles (RQ3), whether clusters match labels (RQ4), whether content or cluster based recommendation beats popularity (RQ5), and whether diet models transfer to another site (RQ6).

## 2. Related work

Majumder et al. (2019) released the Food.com recipes and interactions used here, for personalised recipe generation. Su et al. (2014) classified the cuisine of a recipe from its ingredients. Freyne and Berkovsky (2010) studied content-based and collaborative algorithms for recipe recommendation, and Trattner and Elsweiler (2017) survey the field. Elsweiler et al. (2017) looked at steering recommendations towards healthier recipes. Krichene and Rendle (2020) showed that metrics computed on sampled negatives can order recommenders incorrectly, which is why section 4.6 ranks against all recipes.

The study differs from cuisine classification in one respect: a diet label can be derived by a rule from the ingredients. That rule is a strong baseline, and every learned model is compared with it.

## 3. Data

### 3.1 Sources and cleaning (phases 1 and 2)

| Source | Use | Size after cleaning |
|---|---|---|
| Food.com recipes | features, labels | 230,233 recipes |
| Food.com interactions | recommendation | 496,284 likes, 15,985 users, 37,656 recipes |
| Epicurious | external test | 18,148 recipes, 12,849 with a diet label |
| USDA SR Legacy (April 2018) | nutrient density per 100 g | 7,793 foods |

The raw recipe table has 231,637 rows. Cleaning removed 1 row without a name, 53 with zero calories, 1,049 above 5,000 kcal, 244 with a cooking time above one week, and 57 duplicates (same name and same ingredients). The data are a matrix of n recipes and d attributes: calories and % Daily Value columns are continuous, minutes, steps and ingredient counts are discrete, tags and ingredients are sets of categories, and names, steps and descriptions are text.

A like is a rating of 4 or 5. The 5-core filter keeps users and recipes with at least five likes each and raises the density of the matrix from about 0.00002 to 0.0008.

Ingredient phrases were normalised (lower case, singular, preparation words removed). The USDA table was joined by phrase matching with 156 hand-written aliases, covering 96% of the ingredients of an average recipe. Food.com gives no quantities, so the USDA features are unweighted means over the ingredients.

### 3.2 Labels

- Calorie level: training tertiles, cut at 217.9 and 431.8 kcal per serving.
- Diet: from author tags only. There are 9,975 vegan, 25,504 vegetarian (not vegan) and 70,008 meat, poultry or seafood recipes. The other 124,746 stay unlabelled and are not used to train or test diet models.

### 3.3 Descriptive statistics (phase 3)

Calories correlate with fat (0.87), saturated fat (0.78), carbohydrate (0.78) and protein (0.60), and hardly with minutes (0.09). The Atwater formula, 9 kcal per gram of fat and 4 per gram of carbohydrate and protein (Merrill and Watt, 1955), rebuilds calories from the % Daily Value columns with R² = 0.992. A model that sees these columns is recomputing calories. This setting, experiment A, is therefore reported only as a ceiling.

![Correlation](figures/p03_correlation.png)

## 4. Methods

### 4.1 What was done, with which algorithm, in which order, and why

| Step | Algorithm | How it is used | Why here |
|---|---|---|---|
| 1. Split | group shuffle split, 5-fold group CV | recipes sharing a name or ingredient set stay together | near-copies in train and test would inflate scores |
| 2. Representation | binary bag, TF-IDF, rule counts, USDA means | fitted on training folds | models need numbers, and the test set must stay unseen |
| 3. Scaling | min-max for k-NN, K-means and SOM; z-score for PCA and for the nutrition models | log(1 + x) first, because columns are skewed | distances depend on units |
| 4. Selection | variance, Laplacian score, forward and backward search, Lasso, forest importance | training rows only | shows which columns carry the signal |
| 5. Reduction | PCA on 10 numeric columns, SVD with 100 components on 6,235 ingredients | SVD vectors feed clustering and recommendation; k-NN gets its own SVD per fold | distances are unreliable in sparse high dimensions |
| 6. Clustering | K-means, AHC, DBSCAN, SOM | on ingredient vectors and on numeric columns | descriptive view without labels |
| 7. Classification | k-NN, Perceptron, SVM, trees, Naive Bayes, Logistic Regression | same 10,000 rows for all models | fair comparison, kernel methods do not scale further |
| 8. Ensemble | voting, bagging, random forest, rule plus forest | full training set | tests the error formula and the rule |
| 9. Recommendation | content, clusters, collaborative filtering | uses the outputs of steps 5, 6 and 8 | application |
| 10. Evaluation | bootstrap, McNemar, Holm | held-out data | final evidence |

Statistics, distances, scaling, PCA, K-means, AHC, DBSCAN, SOM, the Laplacian score, the wrapper searches and all cluster indices are implemented in `src/` and checked against scipy or scikit-learn in `tests/`. SVMs, trees, forests, Lasso and truncated SVD come from scikit-learn.

### 4.2 Ingredient rule

Each ingredient is judged meat, animal, unsure or plant by a word list. A recipe with any meat is "meat", otherwise with any animal product "vegetarian", otherwise "vegan". The list was written from training rows and frozen by hash before the test set was used.

### 4.3 Hybrid

On the training rows, the purity of each rule outcome is measured. The rule decides where its purity is at least 0.95, and the random forest decides the rest. Only the meat outcome qualifies (purity 0.993). Purity is 0.940 for "animal product, no meat" and 0.628 for "plants only".

### 4.4 Ensemble error

For B independent binary models with error ε, the majority vote is wrong with probability e = Σ C(B, i) εⁱ (1 − ε)^(B − i), summed over i > B / 2. The formula is compared with measured errors on the vegan task.

### 4.5 Statistical tests

Cross-validation scores are compared with the corrected resampled t-test (Nadeau and Bengio, 2003), test-set scores with a paired bootstrap (2,000 resamples) and the McNemar test (1947). Holm correction is applied within each family. Leave-p-out was not run, because it needs C(n, p) fits.

### 4.6 Recommendation protocol

The last like of every user is the test item, the one before it is used for tuning. The test item is ranked against all 37,656 recipes except those the user already liked. With one relevant item, NDCG@10 is 1 / log2(rank + 1) if the rank is at most 10, else 0.

## 5. Results

### 5.1 Representation, scaling and selection (phases 4 and 5)

For diet, 5-fold macro F1 of a logistic regression rises from 0.742 (bag) to 0.805 (TF-IDF) and 0.839 when the rule counts are added. USDA and size features add nothing measurable. For calories the range is 0.499 to 0.511.

With k-NN on the numeric columns, taking logs matters more than the choice of distance: the best score is 0.612 (log, min-max, Manhattan) against 0.588 for raw values.

Forward and backward search agree. Three columns, fat, carbohydrate and protein, give 0.855 for calorie level, and all nine give 0.857. These are the three variables of the Atwater formula. Variance ranking selects ingredients slightly better than the Laplacian score at every size tested (0.561 against 0.555 with 100 ingredients), and both beat a random choice (0.356).

![Selection](figures/p05a_selection.png)

PCA needs 4 components for 80% of the variance and 6 for 90%. PC1 is the overall amount of nutrients, PC2 is sugar and carbohydrate, PC3 is recipe complexity (minutes, steps, ingredients). SVD with 100 components keeps 59% of the energy of the ingredient matrix.

![PCA](figures/p05b_pca.png)

### 5.2 Clustering (phase 6)

All algorithms ran on the same 3,000 labelled training recipes.

| View | Algorithm | Clusters | Largest cluster | Davies-Bouldin | Dunn | NMI diet | NMI calorie |
|---|---|---|---|---|---|---|---|
| ingredients | K-means | 20 | 10% | 3.219 | 0.222 | 0.050 | 0.014 |
| ingredients | AHC single | 20 | 99% | 0.970 | 0.600 | 0.013 | 0.015 |
| ingredients | AHC complete | 20 | 17% | 4.453 | 0.286 | 0.028 | 0.011 |
| ingredients | DBSCAN | 1 + 11 noise | 100% | n/a | n/a | 0.000 | 0.000 |
| ingredients | SOM | 20 | 15% | 3.431 | 0.286 | 0.057 | 0.014 |
| numeric | K-means | 4 | 33% | 1.578 | 0.050 | 0.124 | 0.333 |
| numeric | AHC single | 4 | 100% | 0.447 | 0.232 | 0.003 | 0.002 |
| numeric | AHC complete | 4 | 59% | 2.241 | 0.047 | 0.109 | 0.222 |
| numeric | DBSCAN | 1 + 133 noise | 96% | n/a | n/a | 0.000 | 0.000 |
| numeric | SOM | 4 | 57% | 1.563 | 0.028 | 0.098 | 0.243 |

Single linkage has the best internal indices and no use: it puts nearly everything in one cluster by chaining. Internal indices alone would have selected it. Its accuracy (0.67) also equals the share of the largest class, so accuracy and Rand index must be read next to the "one cluster" row in `p06_clustering.csv`. DBSCAN finds one dense region, which means that these recipes do not form groups separated by low density. Its noise points are useful as anomalies: 48 of the 82 recipes flagged by |z| > 3 in the sample are also DBSCAN noise. The calorie NMI of the numeric view is inflated, because calories are one of its input columns.

![Clustering](figures/p06_ahc_som.png)

### 5.3 Classification (phase 7)

Five-fold grouped cross-validation on 10,000 training recipes, macro F1:

| Model | Calorie | Diet | Vegan |
|---|---|---|---|
| Experiment A ceiling (tree) | 0.939 | n/a | n/a |
| SVM, Gaussian kernel | 0.511 | 0.827 | 0.820 |
| SVM, polynomial kernel | 0.510 | 0.838 | 0.834 |
| Logistic Regression | 0.506 | 0.834 | 0.829 |
| Linear SVM | 0.503 | 0.842 | 0.828 |
| Random Forest | 0.497 | 0.854 | 0.845 |
| Naive Bayes | 0.464 | 0.756 | 0.792 |
| Perceptron | 0.451 | 0.805 | 0.800 |
| Decision Tree, Gini | 0.430 | 0.808 | 0.810 |
| Decision Tree, entropy | 0.414 | 0.802 | 0.802 |
| k-NN, best k and distance | 0.394 | 0.626 | 0.650 |
| Ingredient rule | n/a | 0.852 | 0.848 |
| Stratified random | 0.342 | 0.332 | 0.495 |

With 10,000 recipes no model is significantly better than the rule on diet or vegan. On the vegan task the forest has a higher AUC (0.965 against 0.929), because it can rank recipes while the rule only answers yes or no. k-NN is the weakest learner: many recipes share frequent ingredients such as salt and butter, which say little about diet. The learning curves still rise at the full training size, by 0.025 for calories between 32,000 and 147,000 recipes.

![ROC](figures/p07_confusion_roc.png)

### 5.4 Ensembles and hybrid (phase 8)

| Method, vegan task | Mean tree error | Formula, 101 trees | Measured, 101 trees | Error correlation |
|---|---|---|---|---|
| Bagging | 0.078 | below 0.0001 | 0.063 | 0.49 |
| Random forest (fully grown) | 0.105 | below 0.0001 | 0.075 | 0.36 |

The formula predicts an error near zero with 11 trees. The measured error falls by 19% (bagging) and 25% (forest) and then stops, because the trees make the same mistakes. Voting over Logistic Regression, linear SVM, Naive Bayes and k-NN gives 0.838 on diet against 0.842 for its best member. Logistic Regression and the SVM have an error correlation of 0.90, so they act almost as one voter.

On the full training set the hybrid (0.8603) and the random forest (0.8601) are equal, and both are above the rule (0.8544, p = 0.013 for the hybrid).

![Ensembles](figures/p08_ensemble.png)

### 5.5 Final evaluation (phase 10)

| Task | Model | Food.com test, macro F1 [95% interval] | Epicurious, macro F1 [95% interval] |
|---|---|---|---|
| Diet | Hybrid | 0.8563 [0.8498, 0.8629] | 0.9251 [0.9195, 0.9311] |
| Diet | Random Forest | 0.8563 [0.8498, 0.8629] | 0.9248 [0.9193, 0.9308] |
| Diet | Linear SVM | 0.8551 [0.8485, 0.8616] | 0.9054 [0.8991, 0.9120] |
| Diet | Logistic Regression | 0.8513 [0.8445, 0.8579] | 0.8988 [0.8926, 0.9054] |
| Diet | Ingredient rule | 0.8498 [0.8433, 0.8563] | 0.9262 [0.9206, 0.9319] |
| Diet | Naive Bayes | 0.7778 [0.7702, 0.7852] | 0.8242 [0.8165, 0.8322] |
| Vegan | Random Forest | 0.8475 [0.8399, 0.8551] | 0.9184 [0.9113, 0.9254] |
| Vegan | Ingredient rule | 0.8435 [0.8359, 0.8513] | 0.9167 [0.9095, 0.9234] |
| Vegan | Logistic Regression | 0.8290 [0.8216, 0.8368] | 0.8854 [0.8777, 0.8930] |
| Calorie | Experiment A ceiling | 0.9642 [0.9625, 0.9658] | n/a |
| Calorie | Logistic Regression | 0.5585 [0.5539, 0.5632] | n/a |
| Calorie | Random Forest | 0.5516 [0.5471, 0.5562] | n/a |
| Calorie | Stratified random | 0.3352 [0.3310, 0.3395] | n/a |

![Final](figures/p10_final.png)

| Hypothesis | Outcome | Evidence |
|---|---|---|
| H1: ingredients beat chance and stay at least 0.15 below the ceiling | supported | +0.223 [0.217, 0.230] over chance, 0.406 [0.401, 0.410] below the ceiling |
| H2: hybrid > best model > rule | partly supported | hybrid and forest are equal; both beat the rule by 0.0065 [0.004, 0.009], Holm-adjusted p = 0.008 |
| H3: real ensembles do worse than the formula | supported | 0.063 measured against less than 0.0001 predicted |
| H4: NMI below 0.2 for every algorithm | supported for diet, not for calories | diet at most 0.124; calories up to 0.333 in the view that contains calories |
| H5: content-based beats popularity | rejected | NDCG@10 of 0.0004 against 0.0118 |
| H6: lower macro F1 on Epicurious | rejected | 0.925 on Epicurious against 0.856 on Food.com |

### 5.6 Ablation

One feature block was removed at a time (linear SVM, 3-fold CV on 60,000 training recipes). For diet, removing the rule counts costs 0.012, removing TF-IDF changes nothing (-0.0001), and removing the bag raises the score by 0.004. For calories, removing the bag costs 0.006 and TF-IDF 0.004; rule, USDA and size cost 0.002 or less, which is within the fold deviation (about 0.003).

### 5.7 Error analysis

The hybrid makes 1,537 errors on 21,130 test recipes. Of these, 1,192 (78%) are in recipes where the rule sees no meat and no animal product, and most of these are swaps between vegan and vegetarian. In the training data, 34% of the recipes with only plant ingredients are tagged vegetarian and not vegan. A ketchup made of tomato juice, vinegar, sugar and spices is one example. The author did not say it is vegan, and the model is counted wrong for saying so. The question "meat or not" alone reaches a macro F1 of 0.985.

This also explains H6. The rule agrees with Epicurious labels more closely (kappa 0.918) than with Food.com tags (0.847), so the Food.com score is limited by its tags more than by the models.

### 5.8 Recommendation (phase 9)

| Method | HR@10 | NDCG@10 [95% interval] |
|---|---|---|
| Content + popularity (weight 0.1) | 0.0261 | 0.0130 [0.0117, 0.0144] |
| User clusters | 0.0240 | 0.0122 [0.0109, 0.0137] |
| Popularity | 0.0242 | 0.0118 [0.0105, 0.0130] |
| Recipe clusters | 0.0151 | 0.0082 [0.0071, 0.0093] |
| Item CF + content (weight 0.3) | 0.0038 | 0.0020 [0.0015, 0.0026] |
| Item-based CF | 0.0032 | 0.0017 [0.0012, 0.0022] |
| Content, weighted ingredients | 0.0024 | 0.0012 [0.0008, 0.0016] |
| Content, SVD | 0.0008 | 0.0004 [0.0002, 0.0006] |
| Random | 0.0004 | 0.0002 [0.0001, 0.0004] |

Similar ingredients are a poor predictor of the next recipe a user rates highly. Adding a small content weight to popularity gives +0.0012 NDCG@10 (Holm-adjusted p = 0.016). User clusters do not differ from popularity (p = 0.46).

The function `Recommender.recommend(liked_ids, diet, calorie, k)` uses this blend and filters by diet and calorie level. The diet comes from the author tag when there is one and from the hybrid for the 124,746 untagged recipes. Example output is in `p09_examples.csv`.

![Recommenders](figures/p09_recommenders.png)

## 6. Limitations

1. Diet models are trained and tested on tagged recipes. Their accuracy on the 124,746 untagged recipes is unknown until the manual audit is done. The hybrid marks 64% of them vegetarian, a share that cannot be checked with the current labels.
2. The manual audit (80 recipes, `audit/audit_sheet.csv`) needs a human annotator and has not been filled in. Cohen's kappa between a person and the tags is therefore missing. The kappa values above compare the rule with the tags.
3. A vegan filter based on these predictions is not safe for allergies or strict diets: precision for vegan is 0.62 on Food.com, although many of the counted errors come from missing tags.
4. Quantities are missing in Food.com, which limits calorie prediction and makes the USDA features rough averages.
5. Popularity uses likes from the whole training period, including some made after a given user's test like. All methods share this advantage, popularity most of all.
6. Clustering indices were computed on 3,000 recipes, because AHC and the Dunn index need all pairwise distances.
7. Epicurious ingredient lines were mapped to the Food.com vocabulary by longest match. A line such as "vegetable or chicken stock" counts as chicken stock.

## 7. Conclusion

For diet, a short list of ingredient words does nearly all the work. Learning adds 0.0065 macro F1 on the site it was trained on and nothing on another site. Better labels would help more than better models, since 78% of the remaining errors are in plant-only recipes whose tags are inconsistent. For calories, the ingredient list without quantities supports a rough guess (0.559 against 0.335 by chance). For recommendation, popularity with a small content term was the best of the nine methods tested.

## 8. Reproducibility

`python main.py` unzips the data and runs all phases with fixed seeds. Package versions are pinned in `requirements.txt`. `python main.py --test` runs the unit tests. A second run of phases 1 to 9 and the ablation gave identical tables. In phase 10 the scores were identical and the bootstrap interval ends moved by at most 0.0011, because the order of the models changed the random draws. The notebook `colab/food_recipe_data_mining.ipynb` runs the same code cell by cell and shows every table and figure. It gave the same 53 tables. Cross-validation folds depend on the scikit-learn version, so the notebook installs the pinned one.

## References

1. Breiman, L. (1996). Bagging predictors. Machine Learning, 24(2), 123-140. https://doi.org/10.1007/BF00058655
2. Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32. https://doi.org/10.1023/A:1010933404324
3. Cohen, J. (1960). A coefficient of agreement for nominal scales. Educational and Psychological Measurement, 20(1), 37-46. https://doi.org/10.1177/001316446002000104
4. Cortes, C., and Vapnik, V. (1995). Support-vector networks. Machine Learning, 20(3), 273-297. https://doi.org/10.1007/BF00994018
5. Davies, D., and Bouldin, D. (1979). A cluster separation measure. IEEE TPAMI, 1(2), 224-227. https://doi.org/10.1109/TPAMI.1979.4766909
6. Dunn, J. (1973). A fuzzy relative of the ISODATA process and its use in detecting compact well-separated clusters. Journal of Cybernetics, 3(3), 32-57. https://doi.org/10.1080/01969727308546046
7. Elsweiler, D., Trattner, C., and Harvey, M. (2017). Exploiting food choice biases for healthier recipe recommendation. SIGIR, 575-584. https://doi.org/10.1145/3077136.3080826
8. Ester, M., Kriegel, H.-P., Sander, J., and Xu, X. (1996). A density-based algorithm for discovering clusters in large spatial databases with noise. KDD-96, 226-231.
9. Fayyad, U., Piatetsky-Shapiro, G., and Smyth, P. (1996). From data mining to knowledge discovery in databases. AI Magazine, 17(3), 37-54. https://doi.org/10.1609/aimag.v17i3.1230
10. Freyne, J., and Berkovsky, S. (2010). Intelligent food planning: personalized recipe recommendation. IUI, 321-324. https://doi.org/10.1145/1719970.1720021
11. He, X., Cai, D., and Niyogi, P. (2005). Laplacian score for feature selection. NIPS 18, 507-514.
12. Kohonen, T. (1982). Self-organized formation of topologically correct feature maps. Biological Cybernetics, 43(1), 59-69. https://doi.org/10.1007/BF00337288
13. Krichene, W., and Rendle, S. (2020). On sampled metrics for item recommendation. KDD, 1748-1757. https://doi.org/10.1145/3394486.3403226
14. Majumder, B. P., Li, S., Ni, J., and McAuley, J. (2019). Generating personalized recipes from historical user preferences. EMNLP-IJCNLP. https://doi.org/10.18653/v1/D19-1613
15. McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika, 12(2), 153-157. https://doi.org/10.1007/BF02295996
16. Merrill, A., and Watt, B. (1955). Energy value of foods: basis and derivation. USDA Agriculture Handbook 74.
17. Nadeau, C., and Bengio, Y. (2003). Inference for the generalization error. Machine Learning, 52(3), 239-281. https://doi.org/10.1023/A:1024068626366
18. Su, H., Lin, T.-W., Li, C.-T., Shan, M.-K., and Chang, J. (2014). Automatic recipe cuisine classification by ingredients. UbiComp Adjunct, 565-570. https://doi.org/10.1145/2638728.2641335
19. Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. JRSS Series B, 58(1), 267-288. https://doi.org/10.1111/j.2517-6161.1996.tb02080.x
20. Trattner, C., and Elsweiler, D. (2017). Food recommender systems: important contributions, challenges and future research directions. arXiv:1711.02760.
