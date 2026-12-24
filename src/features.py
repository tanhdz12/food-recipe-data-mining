"""Phase 4. Recipe features. Every fitted part sees training rows only."""
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .config import MIN_DF
from .rules import counts
from .usda import FEATURES as USDA


def identity(x):
    return x


def words(ingredients):
    return [w for p in ingredients for w in p.split()]


BLOCKS = ("bag", "tfidf", "rule", "usda", "size")


class RecipeFeatures:
    """Blocks: bag   binary bag of ingredient phrases (x_ij = 1 if recipe i uses ingredient j)
               tfidf TF-IDF over the words of the phrases
               rule  counts of meat, animal and unsure ingredients
               usda  mean nutrient density of the matched ingredients
               size  number of ingredients, steps and log minutes
    Numeric blocks are min-max scaled so that they share the 0 to 1 range of the sparse blocks."""

    def __init__(self, blocks=("bag", "tfidf", "rule"), min_df=MIN_DF):
        self.blocks, self.min_df = tuple(blocks), min_df

    def _dense(self, df):
        parts, names = [], []
        if "rule" in self.blocks:
            parts.append(np.log1p(np.array([counts(x) for x in df["ingredients"]], float)))
            names += ["n_meat", "n_animal", "n_unsure"]
        if "usda" in self.blocks:
            parts.append(np.log1p(df[USDA].to_numpy(float)))
            names += USDA
        if "size" in self.blocks:
            parts.append(np.log1p(df[["n_ingredients", "n_steps", "minutes"]].to_numpy(float)))
            names += ["n_ingredients", "n_steps", "minutes"]
        return (np.hstack(parts) if parts else np.empty((len(df), 0))), names

    def fit(self, df):
        if "bag" in self.blocks:
            self.bag_ = CountVectorizer(analyzer=identity, binary=True, min_df=self.min_df).fit(df["ingredients"])
        if "tfidf" in self.blocks:
            self.tfidf_ = TfidfVectorizer(analyzer=words, min_df=self.min_df, sublinear_tf=True).fit(df["ingredients"])
        D, self.dense_names_ = self._dense(df)
        if D.shape[1]:
            self.fill_ = np.nanmean(D, axis=0)
            D = np.where(np.isnan(D), self.fill_, D)
            self.min_, span = D.min(0), D.max(0) - D.min(0)
            self.span_ = np.where(span == 0, 1, span)
        return self

    def transform(self, df):
        parts = []
        if "bag" in self.blocks:
            parts.append(self.bag_.transform(df["ingredients"]).astype(float))
        if "tfidf" in self.blocks:
            parts.append(self.tfidf_.transform(df["ingredients"]))
        D, _ = self._dense(df)
        if D.shape[1]:
            D = np.where(np.isnan(D), self.fill_, D)
            parts.append(sp.csr_matrix((D - self.min_) / self.span_))
        return sp.hstack(parts, format="csr")

    def names(self):
        out = [f"bag:{n}" for n in self.bag_.get_feature_names_out()] if "bag" in self.blocks else []
        out += [f"word:{n}" for n in self.tfidf_.get_feature_names_out()] if "tfidf" in self.blocks else []
        return np.array(out + self.dense_names_)
