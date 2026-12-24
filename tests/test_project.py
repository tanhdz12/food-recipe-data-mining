"""Checks on the parts specific to this project."""
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.svm import SVC

from src import data, rules, significance as sig, tasks, text
from src.features import RecipeFeatures
from src.hybrid import CASES, Hybrid, rule_case
from src.models import GramSVC
from src.recommender import rank_of_target

rng = np.random.default_rng(0)


@pytest.mark.parametrize("raw,want", [("fresh ground black pepper", "ground black pepper"), ("lemons, juice of", "lemon juice"),
                                      ("boneless skinless chicken breasts", "chicken breast"), ("whole milk", "whole milk"),
                                      ("tomatoes", "tomato"), ("bay leaves", "bay leaf"), ("eggs", "egg"),
                                      ("strawberries", "strawberry"), ("couscous", "couscous")])
def test_normalize(raw, want):
    assert text.normalize(raw) == want


def test_match_line_finds_longest_phrase():
    vocab = {"chicken", "chicken stock", "onion", "olive oil"}
    assert text.match_line("4 cups low-sodium chicken stock (or water)", vocab) == ["chicken stock"]
    assert text.match_line("2 tablespoons extra-virgin olive oil, divided", vocab) == ["olive oil"]


@pytest.mark.parametrize("ing,want", [("goat cheese", "animal"), ("celery rib", "plant"), ("coconut milk", "plant"),
                                      ("chicken broth", "meat"), ("vegan chicken broth", "plant"), ("butternut squash", "plant"),
                                      ("eggplant", "plant"), ("hamburger bun", "unsure"), ("peanut butter", "plant"),
                                      ("cream tartar", "plant"), ("fish sauce", "meat"), ("honey", "animal")])
def test_rule_verdicts(ing, want):
    assert rules.verdict(ing) == want


def test_diet_from_tags():
    assert data.diet_from_tags({"vegan", "vegetarian"}) == "vegan"
    assert data.diet_from_tags({"vegetarian", "beef"}) is None
    assert data.diet_from_tags({"desserts"}) is None
    assert data.diet_from_tags({"poultry"}) == "meat"


def test_groups_link_same_name_or_same_ingredients():
    d = pd.DataFrame({"name_key": ["a", "a", "b", "c"], "ing_key": ["x", "y", "y", "z"]})
    g = data.make_groups(d)
    assert g[0] == g[1] == g[2] != g[3]


def test_kcore():
    d = pd.DataFrame([(u, i) for u in range(6) for i in range(6)] + [(9, 0), (0, 9)], columns=["user_id", "recipe_id"])
    k = data.kcore(d, 5)
    assert len(k) == 36 and k.groupby("user_id").size().min() >= 5 and k.groupby("recipe_id").size().min() >= 5


def test_features_do_not_see_test_rows():
    tr = pd.DataFrame({"ingredients": [["salt", "beef"], ["salt", "egg"], ["salt", "egg"]]})
    te = pd.DataFrame({"ingredients": [["salt", "truffle"]]})
    f = RecipeFeatures(("bag", "tfidf", "rule"), min_df=1).fit(tr)
    assert not any("truffle" in n for n in f.names())
    assert f.transform(te).shape[1] == len(f.names())


def test_gram_svc_equals_svc():
    X = sp.random(300, 40, 0.2, random_state=1, format="csr")
    y = (np.asarray(X[:, :5].sum(1)).ravel() > 0.4).astype(int)
    for ours, ref in [(GramSVC("rbf", C=3.0), SVC(C=3.0, class_weight="balanced")),
                      (GramSVC("poly", C=1.0), SVC(kernel="poly", degree=2, coef0=1, class_weight="balanced"))]:
        a, b = ours.fit(X[:200], y[:200]), ref.fit(X[:200], y[:200])
        assert np.allclose(a.decision_function(X[200:]), b.decision_function(X[200:]), atol=1e-2)


def test_hybrid_follows_rule_only_when_confident():
    ing = [["beef"]] * 50 + [["butter"]] * 50 + [["rice"]] * 50
    y = np.array([2] * 50 + [1] * 30 + [0] * 20 + [0] * 25 + [1] * 25)
    h = Hybrid(0.95).fit(ing, y)
    assert h.trusted_ == {"meat"}
    assert h.predict([["beef"], ["butter"], ["rice"]], np.array([0, 0, 1])).tolist() == [2, 0, 1]
    assert set(rule_case(ing)) <= set(CASES)


def test_bootstrap_matches_direct_macro_f1():
    y, p = rng.integers(0, 3, 500), rng.integers(0, 3, 500)
    C = np.zeros((1, 3, 3))
    np.add.at(C[0], (y, p), 1)
    assert sig.f1_from_confusion(C)[0] == pytest.approx(f1_score(y, p, average="macro"))
    b = sig.bootstrap_f1(y, [p, y], B=300)
    assert b[:, 0].mean() == pytest.approx(f1_score(y, p, average="macro"), abs=0.01) and (b[:, 1] == 1).all()


def test_holm_and_mcnemar():
    assert np.allclose(sig.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    y = np.zeros(20, int)
    p, q = y.copy(), y.copy()
    q[:10] = 1
    assert sig.mcnemar(y, p, q)[:2] == (10, 0) and sig.mcnemar(y, p, q)[2] < 0.01


def test_rank_ignores_seen_items():
    s = np.array([[0.9, 0.5, 0.7, 0.1]])
    seen = sp.csr_matrix(np.array([[1, 0, 0, 0]]))
    assert rank_of_target(s, seen, np.array([1]))[0] == 2


def test_saved_split_has_no_shared_group():
    try:
        d = tasks.load_recipes()
    except FileNotFoundError:
        pytest.skip("run phase 1 first")
    a, b = d[d["split"] == "train"], d[d["split"] == "test"]
    assert not set(a["group"]) & set(b["group"])
    assert not set(a["ingredients"].map(lambda x: "|".join(sorted(x)))) & set(b["ingredients"].map(lambda x: "|".join(sorted(x))))


def test_kappa_definition():
    a, b = [0, 0, 1, 1], [0, 1, 1, 1]
    po, pe = 0.75, 0.5 * 0.25 + 0.5 * 0.75
    assert cohen_kappa_score(a, b) == pytest.approx((po - pe) / (1 - pe))
