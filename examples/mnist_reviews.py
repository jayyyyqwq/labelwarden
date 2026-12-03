"""Evaluate the MNIST review queue on the human-reviewed subset of label-errors."""

import io
import json
import random
from collections import Counter
from urllib.request import urlopen

import numpy as np

from labelwarden.confident import find_issues

BASE = "https://raw.githubusercontent.com/cleanlab/label-errors/"
REVISION = "6d5d6b31a13216290afc40e5c6319399c4d15c06"


def fetch(path: str) -> bytes:
    with urlopen(f"{BASE}{REVISION}/{path}", timeout=30) as response:
        return response.read()


def verdict(votes: dict[str, int]) -> str:
    if votes.get("guessed", 0) >= 3:
        return "correction"
    if votes.get("given", 0) >= 3:
        return "keep"
    return "ambiguous"


def main() -> None:
    labels = np.load(io.BytesIO(fetch("original_test_labels/mnist_test_set_original_labels.npy")))
    path = "cross_validated_predicted_probabilities/mnist_test_set_pyx.npy"
    probs = np.load(io.BytesIO(fetch(path))).astype(float)
    probs /= probs.sum(axis=1, keepdims=True)
    issues = find_issues(probs, labels)
    rows = json.loads(fetch("mturk/mnist_mturk.json"))
    reviewed = {r["id"]: r for r in rows}
    if any(labels[i] != r["given_original_label"] for i, r in reviewed.items()):
        raise ValueError("Row labels differ from the published reviews")

    ranked = issues.worst_first().tolist()
    top = [i for i in ranked if i in reviewed][:20]
    if not top:
        raise ValueError("No flagged examples have human reviews")
    baseline = random.Random(0).sample(sorted(reviewed), len(top))
    print(f"{len(labels)} rows, {len(ranked)} flagged, {len(reviewed)} human-reviewed")
    for name, sample in (("top reviewed flags", top), ("random reviewed rows", baseline)):
        counts = Counter(verdict(reviewed[i]["mturk"]) for i in sample)
        print(name, len(sample), dict(counts))
    for i, row in reviewed.items():
        if verdict(row["mturk"]) == "ambiguous":
            print(
                "Ambiguous example",
                i,
                row["given_original_label"],
                row["our_guessed_label"],
                row["mturk"],
            )
            break


if __name__ == "__main__":
    main()
