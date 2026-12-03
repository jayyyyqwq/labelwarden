# LabelWarden

A label-quality audit using out-of-fold predictions and confident learning.

On the bundled digits benchmark, the audit flagged 127 examples after 144 labels were deliberately flipped. Precision was 87% and recall was 76%.

## Quickstart

Inject known label errors and measure how many of them appear in the ranked review queue.

```sh
uv sync --locked
uv run --locked labelwarden demo
```

Run `bash run.sh` for checks followed by the demo.

[Confident-learning implementation](src/labelwarden/confident.py) · [Label-quality checks](tests/test_quality.py)

## Demo output

![Recovery of injected label errors and ranked examples for review](docs/images/demo.png)

## What problem it solves

Label errors are common, even in the benchmarks everyone trusts, and they
quietly cap what any model can score. The fix is not to eyeball a million
rows. It is to let a model point at the few hundred that look wrong.

`labelwarden` implements confident learning from the paper, in about 100 lines
of numpy, and checks itself the only convincing way: it **breaks a clean
dataset on purpose and sees how many of its own breaks it can find**.

## How it works

```mermaid
flowchart TD
    A[Features X, labels y] --> B[5-fold cross-validation]
    B --> C[Out-of-sample probabilities<br/>from a model that never saw the row]
    C --> D[Per-class bar =<br/>mean confidence of that class's own examples]
    D --> E{Example clears the bar<br/>for a class other than its label?}
    E -- yes --> F[Confident joint counts it:<br/>labelled i, probably j]
    E -- no --> G[Treated as correctly labelled]
    F --> H[Flag, rank by margin,<br/>suggest the label j]
    F --> I[Estimate the noise rate<br/>from the off-diagonal mass]
```

Why cross-validated probabilities: a model scored on rows it trained on has
already memorised the wrong labels and will call them correct.

## Try it

The demo takes the 1,797 handwritten digits bundled with scikit-learn, flips
8% of the labels at random, then audits the damaged copy:

```
handwritten digits: 1797 images, 144 labels flipped on purpose (8%)
flagged 127 examples
  precision 87%   recall 76%   F1 81%
  estimated noise rate 9.2% (true 8.0%)

most suspicious:
    row  labelled  looks like   margin  truly wrong?
    447         0           7    -1.00  yes
   1572         9           7    -1.00  no (a hard example)
   1054         6           5    -1.00  yes
```

"No (a hard example)" means not one of the flips the demo injected. It may be
a genuinely hard digit, or a label error that was already in the data. Open
those rows and look.

## MNIST flags checked against human votes

Five of the 15 flagged digits had a majority vote to replace the original label. Eight had a majority to keep it. For row 2130, two reviewers chose the original 4, two chose the proposed 9, and one chose neither. A flag therefore warrants inspection before changing a label.

| Review queue | Rows | Majority for correction | Majority for original | Ambiguous | Confirmed corrections / reviewed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Highest-ranked flags | 15 | 5 | 8 | 2 | 33.3% |
| Random reviewed rows (seed 0) | 15 | 2 | 12 | 1 | 13.3% |

Run `uv run --locked python examples/mnist_reviews.py` to reproduce the [comparison](examples/mnist_reviews.py). It downloads the original labels, out-of-sample probabilities and five-person reviews from one pinned revision of the [label-errors benchmark](https://github.com/cleanlab/label-errors/tree/6d5d6b31a13216290afc40e5c6319399c4d15c06). It converts the stored half-precision probabilities to full precision, normalizes each row and ranks all 10,000 rows with LabelWarden. All 15 flags had human reviews.

The baseline samples from the upstream study’s 100 preselected review cases. It can overlap the ranked queue. A correction requires at least three votes for the proposed replacement; the denominator includes ambiguous cases. These counts evaluate the ranking on supplied model predictions. They cannot establish the error rate of the full MNIST test set or the performance of the default logistic regression model.

## Audit your own data

```bash
uv run labelwarden audit data.csv --label-col label --out flagged.csv
```

A CSV of numeric feature columns plus one label column. The output lists each
suspect row, its current label, the label it looks like, and a margin (how far
the model prefers another class; more negative is more suspicious).

For images or text, compute embeddings first and put those in the CSV.

## What you get from the library

```python
from labelwarden.audit import audit

issues = audit(X, y)
issues.worst_first()  # indices, most suspicious first
issues.noise_rate  # estimated share of wrong labels
issues.joint  # (given label, true label) counts
```

## Ranking the suspects

Every flagged example gets three label-quality scores, lower meaning more
likely wrong. Pick the one that suits the kind of error you expect:

| `--rank-by` | Best at finding |
|---|---|
| `normalized-margin` (default) | a label that another class clearly beats |
| `self-confidence` | odd or out-of-distribution examples |
| `entropy` | examples the model is unsure about overall |

```bash
uv run labelwarden audit data.csv --rank-by self-confidence --out flagged.csv
```

These three scores are adapted from cleanlab (Apache-2.0); see `NOTICE.md`.

## Limits

- The model that produces probabilities matters. The default is scaled
  logistic regression, which suits the demo and tabular data. It will miss
  errors a weak model cannot see, and it flags hard-but-correct rows too.
- Flagged is not proven wrong. Treat the list as a review queue.
- Recall of 76% on the demo means a quarter of the injected errors slip past.
- Random label flips are the easiest kind of noise. Systematic confusion
  (always labelling 4 as 9) is harder.

## Layout

```
src/labelwarden/confident.py   thresholds, confident joint, issue ranking
src/labelwarden/quality.py     label-quality scores adapted from cleanlab
src/labelwarden/audit.py       cross-validated probabilities, noise injection, scoring
src/labelwarden/cli.py         demo and audit
tests/                         25 tests, including detection on injected noise
```

## Credit

Implements the method of "Confident Learning: Estimating Uncertainty in
Dataset Labels" (Northcutt, Jiang, Chuang). The cleanlab library is the
reference implementation (Apache-2.0). `labelwarden` is a separate, smaller
rewrite of the method from the paper, except for the three label-quality
scores in `quality.py`, which are adapted from cleanlab with its licence and a
list of changes (see `NOTICE.md`).

[MIT licence](LICENSE)
