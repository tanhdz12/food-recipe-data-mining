"""Phase 8. Hybrid of the ingredient rule and a classifier for the diet task."""
import numpy as np

from .rules import counts

CASES = ("meat", "animal", "plant", "plant, unsure items")


def rule_case(ingredients):
    """What the rule sees in each recipe."""
    out = []
    for x in ingredients:
        m, a, u = counts(x)
        out.append("meat" if m else "animal" if a else "plant, unsure items" if u else "plant")
    return np.array(out)


class Hybrid:
    """The rule decides in the cases where its label was right for at least `purity` of the training rows.
    The classifier decides everywhere else."""

    LABEL = {"meat": 2, "animal": 1, "plant": 0, "plant, unsure items": 0}

    def __init__(self, purity=0.95):
        self.purity = purity

    def fit(self, ingredients, y):
        c = rule_case(ingredients)
        self.purity_ = {k: float((y[c == k] == self.LABEL[k]).mean()) for k in CASES if (c == k).any()}
        self.trusted_ = {k for k, v in self.purity_.items() if v >= self.purity}
        return self

    def predict(self, ingredients, model_pred):
        c, out = rule_case(ingredients), np.array(model_pred)
        for k in self.trusted_:
            out[c == k] = self.LABEL[k]
        return out
