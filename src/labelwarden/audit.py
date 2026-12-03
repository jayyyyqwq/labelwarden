"""Audit a labelled dataset: get honest probabilities, then look for errors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from labelwarden.confident import Issues, find_issues


def default_model() -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])


def out_of_sample_probs(
    x: np.ndarray, y: np.ndarray, folds: int = 5, seed: int = 0, model: Pipeline | None = None
) -> np.ndarray:
    """Probabilities for each row from a model that never saw that row.

    Using in-sample probabilities would let the model memorise its own wrong
    labels and report them as correct, which is why this step is cross-validated.
    """
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return cross_val_predict(model or default_model(), x, y, cv=cv, method="predict_proba")


def audit(x: np.ndarray, y: np.ndarray, folds: int = 5, seed: int = 0) -> Issues:
    return find_issues(out_of_sample_probs(x, y, folds, seed), y)


def inject_label_noise(
    y: np.ndarray, rate: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Flip ``round(rate * n)`` labels to a different class. Returns the noisy
    labels and a mask of the flipped positions, for checking a detector."""
    if not 0.0 <= rate < 1.0:
        raise ValueError("rate must be in [0, 1)")
    classes = np.unique(y)
    if len(classes) < 2:
        raise ValueError("need at least two classes to flip between")
    n_flip = round(rate * len(y))
    flipped = np.zeros(len(y), dtype=bool)
    flipped[rng.choice(len(y), size=n_flip, replace=False)] = True

    noisy = y.copy()
    for i in np.flatnonzero(flipped):
        noisy[i] = rng.choice(classes[classes != y[i]])
    return noisy, flipped


@dataclass(frozen=True)
class Detection:
    precision: float
    recall: float
    flagged: int
    truly_wrong: int

    @property
    def f1(self) -> float:
        total = self.precision + self.recall
        return 0.0 if total == 0 else 2 * self.precision * self.recall / total


def score_detection(is_issue: np.ndarray, truly_wrong: np.ndarray) -> Detection:
    hits = int((is_issue & truly_wrong).sum())
    flagged, wrong = int(is_issue.sum()), int(truly_wrong.sum())
    return Detection(
        precision=hits / flagged if flagged else 0.0,
        recall=hits / wrong if wrong else 0.0,
        flagged=flagged,
        truly_wrong=wrong,
    )
