"""Label-quality scores: one number per example, lower meaning more likely mislabelled.

The three scoring functions are adapted from cleanlab (https://github.com/cleanlab/cleanlab),
``cleanlab/rank.py`` and ``cleanlab/internal/label_quality_utils.py``, which are
licensed under the Apache License 2.0. The licence text is in
``licenses/cleanlab-Apache-2.0.txt``.

Changes from the original: the three functions and the entropy helper are
collected in one module; ``scipy.special.xlogy`` is replaced by a NumPy
expression; docstrings are shortened; input validation is added; and the
functions are exposed together through :func:`quality_scores`.
"""

from __future__ import annotations

import numpy as np

CLIPPING_LOWER_BOUND = 1e-6  # as in cleanlab, to keep divisions and logs finite

METHODS = ("normalized-margin", "self-confidence", "entropy")


def _check(labels: np.ndarray, pred_probs: np.ndarray) -> None:
    if pred_probs.ndim != 2 or labels.ndim != 1 or len(labels) != len(pred_probs):
        raise ValueError("pred_probs must be (n, k) and labels (n,)")
    if pred_probs.shape[1] < 2:
        raise ValueError("need at least two classes")
    if np.any(pred_probs < 0) or np.any(pred_probs > 1):
        raise ValueError("all probabilities must be in the interval [0, 1]")


def self_confidence(labels: np.ndarray, pred_probs: np.ndarray) -> np.ndarray:
    """The probability the model gives to each example's own label."""
    _check(labels, pred_probs)
    return pred_probs[np.arange(len(labels)), labels]


def normalized_margin(labels: np.ndarray, pred_probs: np.ndarray) -> np.ndarray:
    """``(p(label) - max p(other class) + 1) / 2``, in [0, 1].

    Works best when another class is clearly better than the given label.
    """
    own = self_confidence(labels, pred_probs)
    n, k = pred_probs.shape
    delete_at = np.arange(n) * k + labels
    best_other = np.max(np.delete(pred_probs, delete_at, axis=None).reshape(n, k - 1), axis=-1)
    return (own - best_other + 1) / 2


def normalized_entropy(pred_probs: np.ndarray) -> np.ndarray:
    """Entropy of each row divided by log(k), so it lies in [0, 1]."""
    safe = np.where(pred_probs > 0, pred_probs, 1.0)
    return -np.sum(np.where(pred_probs > 0, pred_probs * np.log(safe), 0.0), axis=1) / np.log(
        pred_probs.shape[1]
    )


def confidence_weighted_entropy(labels: np.ndarray, pred_probs: np.ndarray) -> np.ndarray:
    """Normalised entropy divided by self-confidence, rescaled to [0, 1].

    Flags examples where the model is both unsure overall and unsure of the label.
    """
    own = np.clip(self_confidence(labels, pred_probs), CLIPPING_LOWER_BOUND, None)
    scores = normalized_entropy(pred_probs) / own
    clipped = np.clip(scores, CLIPPING_LOWER_BOUND, None)
    return np.log(scores + 1) / clipped


def quality_scores(labels: np.ndarray, pred_probs: np.ndarray) -> dict[str, np.ndarray]:
    """All three scores, keyed by the names in :data:`METHODS`."""
    return {
        "normalized-margin": normalized_margin(labels, pred_probs),
        "self-confidence": self_confidence(labels, pred_probs),
        "entropy": confidence_weighted_entropy(labels, pred_probs),
    }
