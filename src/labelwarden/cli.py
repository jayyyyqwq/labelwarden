"""Command line: ``labelwarden demo`` and ``labelwarden audit data.csv``."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits

from labelwarden.audit import audit, inject_label_noise, score_detection
from labelwarden.confident import Issues
from labelwarden.quality import METHODS

TOP_SHOWN = 8


def read_labelled_csv(path: Path, label_col: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Numeric feature columns plus one label column. Returns x, integer y, class names."""
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header or label_col not in header:
            raise ValueError(f"{path} needs a header with a {label_col!r} column")
        label_at = header.index(label_col)
        features: list[list[float]] = []
        labels: list[str] = []
        for line_no, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"{path} line {line_no}: expected {len(header)} columns")
            if not row[label_at].strip():
                raise ValueError(f"{path} line {line_no}: empty {label_col!r}")
            try:
                features.append([float(v) for i, v in enumerate(row) if i != label_at])
            except ValueError:
                raise ValueError(f"{path} line {line_no}: a feature is not a number") from None
            labels.append(row[label_at])
    if not features:
        raise ValueError(f"{path} has no rows")
    x = np.array(features)
    if not np.isfinite(x).all():
        raise ValueError("feature values must be finite")
    names = sorted(set(labels))
    index = {n: i for i, n in enumerate(names)}
    return x, np.array([index[lab] for lab in labels]), names


def write_issues(
    path: Path, issues: Issues, y: np.ndarray, names: list[str], rank_by: str = "normalized-margin"
) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row", "given_label", "suggested_label", "margin"])
        for i in issues.worst_first(rank_by):
            w.writerow([i, names[y[i]], names[issues.suggested[i]], f"{issues.margin[i]:.4f}"])


def run_demo(rate: float, seed: int) -> None:
    digits = load_digits()
    x, y_true = digits.data, digits.target
    y_noisy, flipped = inject_label_noise(y_true, rate, np.random.default_rng(seed))
    issues = audit(x, y_noisy, seed=seed)
    det = score_detection(issues.is_issue, flipped)

    print(
        f"handwritten digits: {len(y_true)} images, "
        f"{flipped.sum()} labels flipped on purpose ({rate:.0%})"
    )
    print(f"flagged {det.flagged} examples")
    print(f"  precision {det.precision:.0%}   recall {det.recall:.0%}   F1 {det.f1:.0%}")
    print(f"  estimated noise rate {issues.noise_rate:.1%} (true {flipped.mean():.1%})\n")
    print("most suspicious:")
    print(f"  {'row':>5}  {'labelled':>8}  {'looks like':>10}  {'margin':>7}  truly wrong?")
    for i in issues.worst_first()[:TOP_SHOWN]:
        print(
            f"  {i:>5}  {y_noisy[i]:>8}  {issues.suggested[i]:>10}  {issues.margin[i]:>+7.2f}  "
            f"{'yes' if flipped[i] else 'no (a hard example)'}"
        )


def run_audit(
    path: Path, label_col: str, out: Path | None, seed: int, rank_by: str = "normalized-margin"
) -> None:
    x, y, names = read_labelled_csv(path, label_col)
    issues = audit(x, y, seed=seed)
    print(f"{len(y)} rows, {len(names)} classes")
    print(f"flagged {int(issues.is_issue.sum())} suspect labels")
    print(f"estimated share of wrong labels: {issues.noise_rate:.1%}")
    for i in issues.worst_first(rank_by)[:TOP_SHOWN]:
        print(f"  row {i}: labelled {names[y[i]]!r}, looks like {names[issues.suggested[i]]!r}")
    if out:
        write_issues(out, issues, y, names, rank_by)
        print(f"wrote {out}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="labelwarden", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="inject label noise into digits and find it again")
    demo.add_argument("--noise", type=float, default=0.08)
    demo.add_argument("--seed", type=int, default=0)
    a = sub.add_parser("audit", help="audit a CSV of numeric features plus a label column")
    a.add_argument("csv", type=Path)
    a.add_argument("--label-col", default="label")
    a.add_argument("--out", type=Path, help="write the flagged rows here")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--rank-by", choices=METHODS, default="normalized-margin")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "demo":
            run_demo(args.noise, args.seed)
        else:
            run_audit(args.csv, args.label_col, args.out, args.seed, args.rank_by)
    except (ValueError, OSError) as e:
        print(f"labelwarden: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
