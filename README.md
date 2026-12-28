# leakfree

**How much does each way of getting a feature wrong inflate your offline metric?** Point-in-time
features with a batch and an online engine, a study of leakage on MovieLens-1M (predict
`rating >= 4`, split by time), and a detector for leaks in feature code.

<!-- results:headline -->
- **A whole-table aggregate inflates AUC by 0.070 to 0.090** (boosted trees, logistic regression).
- **The exact mistake matters:** inflation runs from 0.0006 (a fitted smoothing prior) to 0.50 (leave-one-out, perfect offline and chance in production).
- **No look-ahead needed:** a daily refresh or late labels inflate it by 0.028 to 0.042.
- **A perturbation detector** flagged 13 of 14 planted leaks and 0 of 7 correct features (same author wrote both).
<!-- /results:headline -->

![AUC inflation by leakage scenario, for logistic regression and boosted trees](docs/inflation.svg)

```mermaid
flowchart LR
    F["Feature declarations<br/>catalog.py"] --> B["Batch engine<br/>compute"]
    F --> O["Online store<br/>OnlineStore"]
    E[("Time-ordered events")] --> B
    E --> O
    B <-. "parity tests" .-> O
    B --> X["Experiments<br/>offline, production, trained correctly"]
    X --> R["results/*.json"]
    R --> T["Tables and figure<br/>report.py"]
    U["Any feature function"] --> D["Leak detector<br/>detector.py"]
```

[Findings](#findings) · [Use it](#use-it) · [Run it](#run-it) · [Full report](REPORT.md) ·
[Open questions](RESEARCH.md)

A feature such as "share of good ratings this movie has so far" is easy to compute wrongly in a
batch job: include the row itself, join a whole day's partition, aggregate the full table. The
offline score goes up, or sometimes down, and production does something else.

## Findings

<!-- results:split_sizes -->
800,164 training rows, 200,045 test rows from 1,783 users, 1,000 bootstrap draws.
<!-- /results:split_sizes -->
Offline is what would be reported. Production is the same model fed what production can compute.
Intervals resample test users.

**Leakage, one mistake at a time**

<!-- results:leaks -->
| Scenario | Model | Offline AUC | Production AUC | Trained correctly | Inflation (95% CI) | Cost in production (95% CI) |
|---|---|---|---|---|---|---|
| `own_row_and_ties` | Logistic | 0.8836 | 0.7182 | 0.7951 | +0.1654 [+0.1593, +0.1714] | +0.0769 [+0.0718, +0.0826] |
| `own_row_and_ties` | Boosted trees | 0.9398 | 0.7337 | 0.7938 | +0.2061 [+0.1991, +0.2129] | +0.0601 [+0.0570, +0.0633] |
| `ties_only` | Logistic | 0.8005 | 0.7950 | 0.7951 | +0.0055 [+0.0049, +0.0062] | +0.0001 [-0.0003, +0.0004] |
| `ties_only` | Boosted trees | 0.7961 | 0.7906 | 0.7938 | +0.0055 [+0.0047, +0.0065] | +0.0033 [+0.0022, +0.0044] |
| `same_day` | Logistic | 0.8257 | 0.7206 | 0.7951 | +0.1051 [+0.1001, +0.1104] | +0.0745 [+0.0681, +0.0813] |
| `same_day` | Boosted trees | 0.8923 | 0.7538 | 0.7938 | +0.1385 [+0.1322, +0.1450] | +0.0400 [+0.0371, +0.0430] |
| `same_day_no_self` | Logistic | 0.7994 | 0.7886 | 0.7951 | +0.0109 [+0.0099, +0.0119] | +0.0065 [+0.0055, +0.0075] |
| `same_day_no_self` | Boosted trees | 0.6688 | 0.6487 | 0.7938 | +0.0202 [+0.0123, +0.0283] | +0.1452 [+0.1347, +0.1545] |
| `full_table` | Logistic | 0.8332 | 0.7429 | 0.7951 | +0.0903 [+0.0861, +0.0944] | +0.0521 [+0.0484, +0.0563] |
| `full_table` | Boosted trees | 0.8421 | 0.7726 | 0.7938 | +0.0696 [+0.0661, +0.0730] | +0.0213 [+0.0192, +0.0233] |
| `leave_one_out` | Logistic | 1.0000 | 0.5001 | 0.7951 | +0.4999 [+0.4986, +0.5010] | +0.2949 [+0.2878, +0.3024] |
| `leave_one_out` | Boosted trees | 1.0000 | 0.5188 | 0.7938 | +0.4812 [+0.4783, +0.4841] | +0.2750 [+0.2679, +0.2820] |
| `train_snapshot` | Logistic | 0.6211 | 0.7360 | 0.7951 | -0.1150 [-0.1247, -0.1050] | +0.0591 [+0.0550, +0.0634] |
| `train_snapshot` | Boosted trees | 0.7201 | 0.7731 | 0.7938 | -0.0530 [-0.0604, -0.0461] | +0.0207 [+0.0186, +0.0227] |
| `fitted_prior` | Logistic | 0.7951 | 0.7945 | 0.7951 | +0.0006 [+0.0004, +0.0008] | +0.0005 [+0.0003, +0.0008] |
| `fitted_prior` | Boosted trees | 0.7969 | 0.7963 | 0.7938 | +0.0006 [+0.0002, +0.0009] | -0.0024 [-0.0032, -0.0018] |
<!-- /results:leaks -->

**Gaps with no look-ahead: stale stores and late labels**

<!-- results:pipeline -->
| Scenario | Model | Offline AUC | Production AUC | Trained correctly | Inflation (95% CI) | Cost in production (95% CI) |
|---|---|---|---|---|---|---|
| `daily_refresh` | Logistic | 0.7951 | 0.7667 | 0.7679 | +0.0283 [+0.0247, +0.0323] | +0.0011 [-0.0007, +0.0030] |
| `daily_refresh` | Boosted trees | 0.7938 | 0.7586 | 0.7620 | +0.0353 [+0.0307, +0.0398] | +0.0034 [+0.0001, +0.0068] |
| `label_delay_1d` | Logistic | 0.7951 | 0.7641 | 0.7647 | +0.0310 [+0.0265, +0.0359] | +0.0005 [-0.0016, +0.0027] |
| `label_delay_1d` | Boosted trees | 0.7938 | 0.7557 | 0.7608 | +0.0381 [+0.0331, +0.0434] | +0.0051 [+0.0017, +0.0085] |
| `label_delay_7d` | Logistic | 0.7951 | 0.7611 | 0.7605 | +0.0340 [+0.0293, +0.0394] | -0.0006 [-0.0030, +0.0019] |
| `label_delay_7d` | Boosted trees | 0.7938 | 0.7515 | 0.7475 | +0.0424 [+0.0371, +0.0483] | -0.0040 [-0.0101, +0.0023] |
<!-- /results:pipeline -->

What stands out:

- Inflation depends heavily on the exact mistake, from negligible (a fitted smoothing prior) to a
  perfect offline score that is chance in production (leave-one-out).
- Some mistakes make offline results look *worse* (a training-period snapshot), so "the metric did
  not go up" is not evidence of correct features.
- Daily refresh and label delay inflate AUC without any look-ahead, and retraining on the stale
  values recovers little of it.
- Resampling rows instead of users made intervals far too narrow:

<!-- results:resampling -->
| Model | Resampled | 95% CI of full-table inflation | Width |
|---|---|---|---|
| Logistic | rows | [+0.0890, +0.0916] | 0.0026 |
| Logistic | users | [+0.0861, +0.0944] | 0.0083 |
| Logistic | users and items | [+0.0853, +0.0955] | 0.0102 |
| Boosted trees | rows | [+0.0682, +0.0708] | 0.0025 |
| Boosted trees | users | [+0.0661, +0.0730] | 0.0069 |
| Boosted trees | users and items | [+0.0655, +0.0740] | 0.0085 |
<!-- /results:resampling -->

**Detector.** It perturbs what a row must not see and checks whether the row's features move.

<!-- results:detector_summary -->
On the first 20,000 MovieLens ratings with 50 probes: 13 of 14 planted leaks flagged, 0 of 7 correct features flagged.
<!-- /results:detector_summary -->
The miss is a lookup table built outside the function, which no perturbation of its input can
reach. Rare leaks need more probes. The planted cases were written by the same author as the
detector.

**Negative results.** Most single feature families add almost nothing once the others are present,
boosted trees do not beat logistic regression, a random row split did not inflate AUC here, and
the offline engine is about as fast as the usual pandas idiom, not meaningfully faster.

The full study, method, limits and related work are in [REPORT.md](REPORT.md). None of the
techniques here is claimed to be new.

## Use it

Declare a feature once; compute it over a table or serve it one request at a time:

```python
import pandas as pd
from leakfree.features import DAY, Feature, OnlineStore, compute

features = [
    Feature("item_good_rate", ("item",), "mean", value="label", prior=0.5, prior_weight=5),
    Feature("user_ratings_7d", ("user",), "count", window=7 * DAY),   # counts are log1p
]
# events: a time-ordered frame with integer ts, user, item and label columns
events = pd.DataFrame({"ts": [10, 20, 30], "user": [1, 1, 2], "item": [2, 2, 2], "label": [1, 0, 1]})
table = compute(features, events)          # each row sees only earlier events

store = OnlineStore(features)
for event in events.to_dict("records"):    # in time order
    store.ingest(event)
store.get({"user": 1, "item": 2, "ts": int(events.ts.iloc[-1]) + 1})
```

Tests hold both paths to a deliberately naive reference implementation.

Check your own feature function, which may be any code that takes an event table and returns one
row of features per event:

```python
from leakfree.detector import detect

def my_features(events):                   # a leak: the mean includes the row and the future
    return events.groupby("item")[["label"]].transform("mean")

report = detect(my_features, events)       # one row per column, `flagged` marks a leak
```

## Run it

Python 3.11 or newer.

```bash
pip install -r requirements.txt
```

```bash
make test
```

```bash
make smoke
```

```bash
make reproduce
```

`make test` and `make smoke` need no data. `make reproduce` downloads MovieLens-1M (about 6 MB,
under [GroupLens's licence](https://grouplens.org/datasets/movielens/1m/); the data is not
redistributed here), verifies checksums, reruns every experiment and rewrites the tables. On a
shared Apple M4 Max the study, detector validation and benchmarks took about a quarter of an hour
of run time.

## Layout

| Path | What is in it |
|---|---|
| `leakfree/features.py` | declarative features, batch engine, online store |
| `leakfree/catalog.py` | the seven feature families and the leak scenarios |
| `leakfree/detector.py`, `planted.py` | the detector and its ground-truth cases |
| `leakfree/experiment.py`, `configs/` | config-driven experiments |
| `leakfree/stats.py` | user-clustered paired bootstrap |
| `leakfree/report.py`, `docs/` | writes the tables and the figure |
| `results/` | committed results; the headline bullets, figure and tables are generated from them |

To continue the work, start with [RESEARCH.md](RESEARCH.md): extension points, open questions and
how to run each.

## Limits

One dataset and one label; two models with fixed settings; delays and refresh intervals are
simulated; intervals do not include retraining noise or drift; the online store is an in-memory,
single-process reference. MovieLens records when films were rated, often in one sitting, which
makes same-time effects unusually strong.

## Data and licence

The code is under the [Apache License 2.0](LICENSE); to cite it, use [CITATION.cff](CITATION.cff).

The licence covers this repository only, not MovieLens-1M. No ratings, users or movies from it are
committed; `results/` holds aggregate metrics and `data.sha256` holds checksums. The dataset is
GroupLens's, and the README inside its download sets the terms. In short: research use, no
redistribution and no commercial use without permission, no implied endorsement, and publications
must cite F. M. Harper and J. A. Konstan, "The MovieLens Datasets: History and Context", *ACM
TiiS* 5(4), 2015, [doi:10.1145/2827872](https://doi.org/10.1145/2827872).
