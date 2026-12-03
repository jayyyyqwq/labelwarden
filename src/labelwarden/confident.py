"""Confident learning (Northcutt, Jiang and Chuang, 2021), from the paper.

Idea: a model's out-of-sample probabilities are trustworthy when they clear a
per-class bar. If an example labelled ``i`` clears the bar for class ``j``, it
is *confidently* a ``j``. Counting these gives the *confident joint*, a matrix
of (given label, probable true label) that estimates how noisy the labels are
and which examples are wrong.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from labelwarden.quality import METHODS, quality_scores


def _validate(pred_probs: np.ndarray, labels: np.ndarray) -> None:
    if labels.size == 0 or pred_probs.size == 0:
        raise ValueError("need at least one example")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("labels must be integers; map class names to 0..k-1 first")
    if pred_probs.ndim != 2 or labels.ndim != 1 or len(pred_probs) != len(labels):
        raise ValueError("pred_probs must be (n, k) and labels (n,)")
    if labels.min() < 0 or labels.max() >= pred_probs.shape[1]:
        raise ValueError("labels must be integers in [0, k)")
    if not np.allclose(pred_probs.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("each row of pred_probs must sum to 1")
    if len(np.unique(labels)) != pred_probs.shape[1]:
        raise ValueError("every class needs at least one example")


def class_thresholds(pred_probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Per class, the mean probability given to it by examples labelled with it."""
    return np.array([pred_probs[labels == j, j].mean() for j in range(pred_probs.shape[1])])


def confident_joint(pred_probs: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(joint, suggested)``.

    ``joint[i, j]`` estimates how many examples labelled ``i`` are truly ``j``,
    calibrated so rows match the label counts and the total is ``n``.
    ``suggested[n]`` is the class example ``n`` confidently belongs to, or -1
    when it clears no class bar.
    """
    _validate(pred_probs, labels)
    k = pred_probs.shape[1]
    bars = class_thresholds(pred_probs, labels)

    clears = pred_probs >= bars  # (n, k)
    masked = np.where(clears, pred_probs, -np.inf)
    suggested = np.where(clears.any(axis=1), masked.argmax(axis=1), -1)

    counts = np.zeros((k, k))
    for given, true in zip(labels, suggested, strict=True):
        if true >= 0:
            counts[given, true] += 1

    row_totals = counts.sum(axis=1, keepdims=True)
    label_counts = np.bincount(labels, minlength=k).reshape(-1, 1)
    joint = counts / np.where(row_totals == 0, 1, row_totals) * label_counts
    joint *= len(labels) / joint.sum()
    return joint, suggested


@dataclass(frozen=True)
class Issues:
    """Result of looking for label errors."""

    is_issue: np.ndarray  # bool (n,)
    suggested: np.ndarray  # int (n,), -1 where unsure
    margin: np.ndarray  # float (n,), p(given) minus best other class; lower is worse
    noise_rate: float  # estimated share of wrong labels
    joint: np.ndarray  # calibrated confident joint
    quality: dict[str, np.ndarray] = field(default_factory=dict)  # label-quality scores

    def worst_first(self, by: str = "normalized-margin") -> np.ndarray:
        """Indices of flagged examples, most suspicious first.

        ``by`` picks the label-quality score to order by; see ``quality.METHODS``.
        """
        if by not in METHODS:
            raise ValueError(f"unknown ranking {by!r}; choose from {', '.join(METHODS)}")
        idx = np.flatnonzero(self.is_issue)
        return idx[np.argsort(self.quality[by][idx], kind="stable")]


def find_issues(pred_probs: np.ndarray, labels: np.ndarray) -> Issues:
    """Flag examples whose confident class differs from the label they carry."""
    joint, suggested = confident_joint(pred_probs, labels)
    is_issue = (suggested >= 0) & (suggested != labels)

    rows = np.arange(len(labels))
    own = pred_probs[rows, labels]
    others = pred_probs.copy()
    others[rows, labels] = -np.inf
    margin = own - others.max(axis=1)

    off_diagonal = joint.sum() - np.trace(joint)
    return Issues(
        is_issue,
        suggested,
        margin,
        float(off_diagonal / len(labels)),
        joint,
        quality_scores(labels, pred_probs),
    )
