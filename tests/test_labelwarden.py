import numpy as np
import pytest

from labelwarden.audit import (
    Detection,
    audit,
    inject_label_noise,
    out_of_sample_probs,
    score_detection,
)
from labelwarden.cli import main, read_labelled_csv
from labelwarden.confident import class_thresholds, confident_joint, find_issues

# Two classes. Examples 0-2 are labelled 0, 3-5 are labelled 1.
# Example 2 is labelled 0 but the model is sure it is 1: a label error.
PROBS = np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8], [0.1, 0.9], [0.3, 0.7]])
LABELS = np.array([0, 0, 0, 1, 1, 1])


def blobs(n: int = 300, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centres = np.array([[0, 0], [5, 0], [0, 5]], dtype=float)
    y = np.repeat([0, 1, 2], n // 3)
    return centres[y] + rng.normal(0, 1.0, (len(y), 2)), y


def test_class_thresholds_are_mean_self_confidence() -> None:
    bars = class_thresholds(PROBS, LABELS)
    assert bars[0] == pytest.approx((0.9 + 0.8 + 0.1) / 3)
    assert bars[1] == pytest.approx((0.8 + 0.9 + 0.7) / 3)


def test_confident_joint_counts_the_flipped_example() -> None:
    joint, suggested = confident_joint(PROBS, LABELS)
    assert suggested[2] == 1
    assert joint.sum() == pytest.approx(len(LABELS))
    assert joint[0, 1] > 0 and joint[1, 0] == pytest.approx(0.0)
    assert np.allclose(joint.sum(axis=1), np.bincount(LABELS))


def test_find_issues_flags_only_the_wrong_label() -> None:
    issues = find_issues(PROBS, LABELS)
    assert issues.is_issue.tolist() == [False, False, True, False, False, False]
    assert issues.worst_first().tolist() == [2]
    assert issues.margin[2] == pytest.approx(0.1 - 0.9)
    assert issues.noise_rate == pytest.approx(1 / 6)


def test_validation_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        find_issues(PROBS[:, :1], LABELS)  # rows no longer sum to 1
    with pytest.raises(ValueError):
        find_issues(PROBS, np.array([0, 0, 0, 1, 1, 2]))  # label out of range
    with pytest.raises(ValueError):
        find_issues(PROBS, np.zeros(6, dtype=int))  # class 1 has no examples
    with pytest.raises(ValueError):
        find_issues(PROBS[:3], LABELS)  # length mismatch


def test_clean_labels_raise_almost_no_flags() -> None:
    x, y = blobs()
    issues = audit(x, y)
    assert issues.is_issue.mean() < 0.05


def test_injected_noise_is_found_with_good_precision_and_recall() -> None:
    x, y = blobs(600)
    noisy, flipped = inject_label_noise(y, 0.10, np.random.default_rng(1))
    issues = audit(x, noisy)
    det = score_detection(issues.is_issue, flipped)
    assert det.precision > 0.7 and det.recall > 0.7, det
    assert issues.noise_rate == pytest.approx(0.10, abs=0.05)


def test_inject_label_noise_flips_exactly_the_requested_share() -> None:
    y = np.repeat([0, 1, 2], 40)
    noisy, flipped = inject_label_noise(y, 0.25, np.random.default_rng(0))
    assert flipped.sum() == 30
    assert (noisy[flipped] != y[flipped]).all()
    assert (noisy[~flipped] == y[~flipped]).all()


def test_inject_label_noise_validates() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        inject_label_noise(np.array([0, 1]), 1.0, rng)
    with pytest.raises(ValueError):
        inject_label_noise(np.array([0, 0]), 0.5, rng)


def test_out_of_sample_probs_shape_and_normalisation() -> None:
    x, y = blobs(90)
    p = out_of_sample_probs(x, y)
    assert p.shape == (90, 3) and np.allclose(p.sum(axis=1), 1.0)


def test_score_detection_arithmetic() -> None:
    flagged = np.array([True, True, False, False])
    wrong = np.array([True, False, True, False])
    det = score_detection(flagged, wrong)
    assert (det.precision, det.recall, det.f1) == (0.5, 0.5, 0.5)
    assert Detection(0.0, 0.0, 0, 0).f1 == 0.0
    assert score_detection(np.zeros(3, bool), np.zeros(3, bool)).precision == 0.0


def test_csv_reading_and_cli_audit(tmp_path, capsys) -> None:
    x, y = blobs(90)
    rows = ["a,b,label"] + [f"{p[0]:.4f},{p[1]:.4f},c{t}" for p, t in zip(x, y, strict=True)]
    path = tmp_path / "d.csv"
    path.write_text("\n".join(rows), encoding="utf-8")
    xs, ys, names = read_labelled_csv(path, "label")
    assert xs.shape == (90, 2) and names == ["c0", "c1", "c2"] and ys.max() == 2

    out = tmp_path / "issues.csv"
    assert main(["audit", str(path), "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("row,given_label,suggested_label,margin")
    assert "90 rows, 3 classes" in capsys.readouterr().out


def test_csv_without_label_column_is_rejected(tmp_path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_labelled_csv(path, "label")


def test_demo_runs(capsys) -> None:
    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "precision" in out and "estimated noise rate" in out


def test_ragged_and_incomplete_csv_rows_get_a_clear_error(tmp_path) -> None:
    cases = {
        "short row": "a,b,label\n1,2\n",
        "empty label": "a,b,label\n1,2,\n",
        "text feature": "a,b,label\n1,x,c0\n",
        "no rows": "a,b,label\n",
    }
    for name, body in cases.items():
        path = tmp_path / f"{name.replace(' ', '_')}.csv"
        path.write_text(body, encoding="utf-8")
        with pytest.raises(ValueError):
            read_labelled_csv(path, "label")


def test_csv_with_bom_and_blank_lines_reads(tmp_path) -> None:
    path = tmp_path / "ok.csv"
    path.write_bytes(b"\xef\xbb\xbfa,label\n1,x\n\n2,y\n")
    x, y, names = read_labelled_csv(path, "label")
    assert x.shape == (2, 1) and names == ["x", "y"] and y.tolist() == [0, 1]


def test_empty_and_non_integer_labels_are_rejected() -> None:
    with pytest.raises(ValueError):
        find_issues(np.empty((0, 2)), np.array([], dtype=int))
    with pytest.raises(ValueError):
        find_issues(PROBS, np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]))


def test_cli_audit_reports_bad_input_without_a_traceback(tmp_path, capsys) -> None:
    assert main(["audit", str(tmp_path / "missing.csv")]) == 1
    assert "labelwarden:" in capsys.readouterr().err
