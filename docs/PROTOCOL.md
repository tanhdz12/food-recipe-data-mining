# Study protocol

Written on 2026-12-22, before any model was trained. Later changes are listed at the end with a date and a reason.

## 1. Research questions and hypotheses

| ID | Question | Hypothesis | Decision rule |
|---|---|---|---|
| RQ1 | How well do ingredients predict the calorie level of a recipe when the nutrition columns are hidden? | H1: macro F1 is above the stratified random baseline and at least 0.15 below the nutrition ceiling (experiment A) | 95% bootstrap intervals on the test set |
| RQ2 | Does learning from tags beat a fixed ingredient rule for diet, and does a hybrid beat both? | H2: hybrid > best single model > rule, in macro F1 | paired bootstrap on the test set, McNemar test, Holm correction |
| RQ3 | Does the independence formula for ensemble error describe real ensembles? | H3: measured error is higher than the formula predicts, because errors are positively correlated | formula against measured error, error correlation matrix |
| RQ4 | Do clusters found without labels match diet or calorie labels? | H4: NMI below 0.2 for every algorithm | external indices |
| RQ5 | Does a content or cluster based recommender beat popularity? | H5: content-based NDCG@10 > popularity NDCG@10 | paired bootstrap over users |
| RQ6 | Do the diet models transfer to another site? | H6: macro F1 on Epicurious is lower than on the Food.com test set | bootstrap intervals |

## 2. Data

- Food.com recipes and interactions (Kaggle, `shuyangli94/food-com-recipes-and-user-interactions`).
- Epicurious (Kaggle, `hugodarwood/epirecipes`), used once as an external test set.
- USDA FoodData Central, SR Legacy, April 2018 release, for nutrient density per 100 g.

## 3. Tasks and labels

- Task 1, calorie level: low, medium, high. Cut points are the training-set tertiles of calories per serving.
- Task 2, diet: vegan, vegetarian (not vegan), meat (meat, poultry or seafood). Labels come from the author's tags only. A recipe with none of these tags is unlabelled and is left out of tasks 2 and 3. Treating it as "not vegan" would add false negatives, because authors often skip the tag.
- Task 3, vegan against the rest, on the rows of task 2. Used for ROC and AUC.

Tags, recipe names and descriptions are never features, because names and tags can state the label.

## 4. Splitting and leakage control

- Recipes sharing the same normalised name or the same ingredient set form one group. A group never crosses a split.
- 20% of the groups are the test set. Model choice uses 5-fold group cross-validation on the training part.
- Vocabulary, IDF, scaling, SVD, tertiles and feature selection are fitted on training rows only, inside each fold.
- The rule lexicon is written by looking at training rows and frozen (SHA-256 stored) before phase 10.
- Leave-p-out is not run: with n above 80,000 it needs C(n, p) fits.
- The test set and Epicurious are used once, in phase 10.

## 5. Metrics

- Classification: macro F1 (primary), accuracy, per-class precision and recall, confusion matrix, ROC AUC for task 3.
- Clustering: Davies-Bouldin, Dunn; accuracy after Hungarian matching, MI, NMI, Rand, Jaccard.
- Recommendation: HR@10 and NDCG@10, last positive item per user held out, ranking over all items. Sampled negatives are avoided because they can reverse the order of methods (Krichene and Rendle, 2020).

## 6. Statistics

- Cross-validation comparisons use the corrected resampled t-test of Nadeau and Bengio (2003).
- Test-set comparisons use the McNemar test and a paired bootstrap with 2,000 resamples.
- Families of tests are corrected with the Holm method at 0.05.

## 7. Manual audit

80 recipes, 20 from each of vegan, vegetarian, meat and unlabelled, exported without their labels. A person fills in the diet. Cohen's kappa is computed between the person and the tags on the 60 labelled rows.

## 8. Changes after the first version

All on 2026-12-22.

- Outliers with |z| > 3 (log scale) are flagged and left out of phases 3 and 5b only. Removing them from classification would make the test set easier than real recipes.
- The random forest went from 200 to 100 trees after the first cross-validation run, to halve its run time. Diet macro F1 in cross-validation moved from 0.8611 to 0.8601. This happened before phase 10.
- Two blends were added to phase 9 (content with popularity, content with item-based CF). Their weights were chosen on the validation likes.
- Phase 10 was executed more than once to move the ablation into its own script, to give the forests more threads and to check reproducibility, also in the notebook. No model, feature or threshold changed between these runs.
