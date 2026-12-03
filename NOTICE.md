# Third-party code

`src/labelwarden/quality.py` contains functions adapted from
[cleanlab](https://github.com/cleanlab/cleanlab) (`cleanlab/rank.py` and
`cleanlab/internal/label_quality_utils.py`), which is licensed under the Apache
License, Version 2.0. A copy of that licence is in
`licenses/cleanlab-Apache-2.0.txt`.

Changes made: the self-confidence, normalised-margin and confidence-weighted
entropy scores and the normalised-entropy helper were collected into one module,
`scipy.special.xlogy` was replaced by a NumPy expression, docstrings were
shortened, input validation was added, and a `quality_scores` function exposes
the three together. The rest of labelwarden (the confident joint, the issue
finder, the audit and the CLI) is original and is written from the published
paper, not copied.
