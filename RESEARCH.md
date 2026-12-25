# Continuing the research

## Reproduce

```bash
pip install -r requirements.txt
make test        # no data needed
make smoke       # the whole study on synthetic events
make reproduce   # downloads MovieLens-1M, reruns everything, rewrites the tables
```

Every run is described by a JSON file (`configs/`), seeded, and writes:

- `<out>/<job>.json`: metrics and intervals, with the config, library versions and git commit
  that produced them;
- `<predictions_dir>/*.npz`: per-row labels, user ids and predictions, so that new metrics,
  slices and intervals need no refitting. These are row-aligned with the dataset and are not
  committed.

## Extension points

| To add | Where | What to write |
|---|---|---|
| a feature | `leakfree/catalog.py`, `FAMILIES` | one `Feature(...)` line; both engines serve it |
| an aggregation | `leakfree/features.py` | `_asof`, `_State.read`, and its definition in `tests/oracle.py` |
| a leak or pipeline scenario | a config's `scenarios` list | `{"name": ..., "offline": {"upper": "day"}, "serving": {"delay": 3600}}` |
| a model | `leakfree/experiment.py`, `ESTIMATORS`, and `config.MODEL_TYPES` | a function `(seed, params) -> estimator` with `predict_proba` |
| a dataset | `leakfree/data.py`, `from_config` | a time-ordered frame: integer `ts`, `user`, `item`, `label`, `genres` tuple, the `catalog.STATIC` columns |
| a detector test case | `leakfree/planted.py` | a `Case` in `LEAKS` or `CLEAN` |

A config's model names are free, so one run can compare several settings of one model type.
`leakfree/report.py` expects the default names `logistic` and `boosted_trees`.

## Open questions

Each is something this repository does not answer. None has been checked for prior work
beyond the references in REPORT.md, so search the literature before claiming any result.

### 1. How fast does a model degrade with label delay and refresh interval?
Only one day and one week were measured for delay, and one day for refresh.

```bash
make study CONFIG=configs/example_label_delay.json
```
Then read `runs/label_delay/leakage.json`: `cost` is what training on fresh values loses, and
`fixed` AUC against delay is the price of the delay itself. Copy the file and add scenarios for
a finer grid.

### 2. Who is the inflation concentrated on?
A natural hypothesis is that it is largest for users and movies with little history, where one
row is a big share of its own aggregate. The saved predictions are enough to test it:

```python
import numpy as np
from leakfree import config, data, experiment
from leakfree.features import Feature, compute
from leakfree.stats import WeightedAUC

cfg = config.load("configs/default.json")
events = data.from_config(cfg["data"])
cut = experiment.time_split(events, cfg["train_fraction"])
history = compute([Feature("n", ("item",), "count")], events)["n"].to_numpy()[cut:]
saved = np.load("runs/default/leakage_full_table_boosted_trees.npz")
for low, high in zip((0, 3, 5, 7), (3, 5, 7, 99)):  # log1p of earlier ratings of the movie
    m = (history >= low) & (history < high)
    y = saved["y"][m]
    print(low, high, m.sum(),
          WeightedAUC(y, saved["offline"][m])() - WeightedAUC(y, saved["production"][m])())
```
Put a user-clustered interval on each slice with `stats.bootstrap` before believing it.
One run of this snippet put the largest inflation on movies with the least history, but the
pattern was not monotone (the most-rated movies came second). That is a point estimate with no
interval: a lead to test, not a finding.

### 3. Can training be made robust to stale features?
The `cost` column shows what a model trained on fresh values loses when served stale ones, and
`fixed` shows what training on the served values recovers. Untested: training on a random mix of
delays so that one model tolerates a range. Start by stacking `matrix(...)` outputs with
different `delay` values as training rows in a copy of `experiment.leakage`.

### 4. Do higher-capacity models inflate more?
The two models here differ little. Add an estimator that learns user and movie embeddings or
reads the raw history, list it beside the existing two in a config, and compare `inflation`.

### 5. Does any of this carry over to other data?
MovieLens ratings arrive in bursts, long after viewing. A dataset with real-time feedback and
real label delay (ads, ride or delivery events) is the obvious test. Write a loader in
`data.from_config`; `make smoke` shows the shape it must return.

### 6. Find sparse leaks with fewer probes
The detector picks rows uniformly and needs about `1/p` probes for a leak on a fraction `p` of
rows. Leaks often live in special rows (first event of a key, ties, day boundaries). Stratify
the probe rows in `detector.detect` and compare with `validate.power`, which already measures
detection against k; add planted cases that leak only on cold-start rows.

### 7. Catch leaks that happen outside the feature function
The planted lookup table is missed by design. Options to try: make the function under test the
whole pipeline from raw events, or compare training values with values logged at serving time
(`detector.replay_mismatch`) and study how small a sample of logged rows is enough.

### 8. Intervals that include more than test users
Retraining on resampled training users, and combining that with the rolling splits, would say
how much of a difference is training noise or drift. `runs/default/rolling_*` holds the
predictions for each split.
