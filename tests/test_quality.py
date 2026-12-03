import numpy as np
import pytest

from labelwarden.confident import find_issues
from labelwarden.quality import (
    METHODS,
    confidence_weighted_entropy,
    normalized_entropy,
    normalized_margin,
    quality_scores,
    self_confidence,
)

PROBS = np.array(
    [
        [0.90, 0.05, 0.05],  # confidently class 0
        [0.10, 0.80, 0.10],  # confidently class 1
        [0.10, 0.10, 0.80],  # labelled 0 below, but clearly class 2
        [0.34, 0.33, 0.33],  # unsure about everything
    ]
)
LABELS = np.array([0, 1, 0, 0])


def test_self_confidence_is_the_probability_of_the_given_label() -> None:
    assert self_confidence(LABELS, PROBS).tolist() == [0.9, 0.8, 0.1, 0.34]


def test_normalized_margin_matches_the_definition() -> None:
    expected = [
        (0.9 - 0.05 + 1) / 2,
        (0.8 - 0.1 + 1) / 2,
        (0.1 - 0.8 + 1) / 2,
        (0.34 - 0.33 + 1) / 2,
    ]
    assert normalized_margin(LABELS, PROBS) == pytest.approx(expected)
    assert (normalized_margin(LABELS, PROBS) >= 0).all() and (
        normalized_margin(LABELS, PROBS) <= 1
    ).all()


def test_normalized_margin_agrees_with_the_margin_used_for_ranking() -> None:
    issues = find_issues(PROBS, np.array([0, 1, 2, 2]))  # labels differ from the above on purpose
    assert issues.quality["normalized-margin"] == pytest.approx((issues.margin + 1) / 2)


def test_entropy_bounds_and_ordering() -> None:
    h = normalized_entropy(PROBS)
    assert (h >= 0).all() and (h <= 1 + 1e-12).all()
    assert h[3] > h[0], "the unsure row has the highest entropy"
    assert normalized_entropy(np.array([[1.0, 0.0, 0.0]]))[0] == pytest.approx(0.0)
    assert normalized_entropy(np.array([[0.5, 0.5]]))[0] == pytest.approx(1.0)


def test_confidence_weighted_entropy_ranks_the_wrong_label_lowest() -> None:
    scores = confidence_weighted_entropy(LABELS, PROBS)
    assert int(np.argmin(scores)) == 2


def test_every_method_puts_the_clearly_wrong_label_among_the_worst() -> None:
    scores = quality_scores(LABELS, PROBS)
    assert set(scores) == set(METHODS)
    for name, values in scores.items():
        assert int(np.argsort(values)[0]) == 2, name


def test_invalid_probabilities_are_rejected() -> None:
    with pytest.raises(ValueError):
        self_confidence(np.array([0]), np.array([[1.2, -0.2]]))
    with pytest.raises(ValueError):
        self_confidence(np.array([0, 1]), np.array([[0.5, 0.5]]))
    with pytest.raises(ValueError):
        self_confidence(np.array([0]), np.array([[1.0]]))


def test_worst_first_can_rank_by_each_method_and_rejects_unknown_ones() -> None:
    probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.3, 0.7], [0.8, 0.2], [0.1, 0.9], [0.7, 0.3]])
    labels = np.array([0, 1, 0, 1, 1, 0])
    issues = find_issues(probs, labels)
    assert issues.is_issue.any()
    for method in METHODS:
        order = issues.worst_first(method)
        assert set(order.tolist()) == set(np.flatnonzero(issues.is_issue).tolist())
    with pytest.raises(ValueError, match="unknown ranking"):
        issues.worst_first("vibes")
