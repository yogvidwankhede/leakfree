"""The definition of every feature, written the slow and obvious way. Both engines must agree."""
import math

import numpy as np
import pandas as pd

from leakfree.features import NEVER, Feature


def random_events(seed, n=400, span=2000):
    r = np.random.default_rng(seed)
    genres = [("a",), ("b",), ("a", "b"), ("c",), ("a", "c")]
    item = r.integers(0, 9, n)
    return pd.DataFrame({
        "user": r.integers(0, 7, n),
        "item": item,
        "genres": [genres[i % len(genres)] for i in item],
        "label": r.integers(0, 2, n),
        "ts": np.sort(r.integers(0, span, n)),  # many shared timestamps
    })


FEATURES = [
    Feature("u_count", ("user",), "count"),
    Feature("i_mean", ("item",), "mean", prior=0.4, prior_weight=3.0),
    Feature("g_mean", (), "mean"),
    Feature("i_win", ("item",), "mean", window=100),
    Feature("u_win_count", ("user",), "count", window=50),
    Feature("u_recency", ("user",), "recency"),
    Feature("i_age", ("item",), "age"),
    Feature("i_decay", ("item",), "decayed_count", half_life=60),
    Feature("u_decay_mean", ("user",), "decayed_mean", half_life=200),
    Feature("u_last3", ("user",), "last_n_mean", n=3),
    Feature("ui_count", ("user", "item"), "count"),
    Feature("ug_mean", ("user", "genres"), "mean", explode="genres"),
    Feature("i_delayed", ("item",), "mean", delay=75),
    Feature("i_daily", ("item",), "count", snapshot=300),
]


def brute(feature, events, query, upper_of=None, skip=None):
    """`upper_of(t)` replaces the point-in-time bound and `skip` removes one event, which is
    how the deliberate leaks are defined."""
    f, t = feature, int(query["ts"])
    upper = t - f.delay
    if f.snapshot:
        upper = upper // f.snapshot * f.snapshot
    if upper_of:
        upper = upper_of(t)
    values = query[f.explode] if f.explode else [None]
    out = []
    for value in values:
        seen, latest = [], None
        for index, e in enumerate(events.to_dict("records")):
            if not e["ts"] < upper or (f.window and e["ts"] < t - f.window):
                continue
            if all((value in e[c]) if c == f.explode else e[c] == query[c] for c in f.key):
                latest = e["ts"]
                if index != skip:
                    seen.append((e["ts"], e[f.value]))
        out.append(_aggregate(f, t, seen, latest))
    return float(np.mean(out))


def _aggregate(f, t, seen, latest):
    v = [x for _, x in seen]
    smooth = lambda s, c: (s + f.prior * f.prior_weight) / (c + f.prior_weight)
    if f.agg == "count":
        return math.log1p(len(v))
    if f.agg == "mean":
        return smooth(sum(v), len(v))
    if f.agg == "recency":
        return math.log1p(abs(t - seen[-1][0])) if seen else NEVER
    if f.agg == "age":
        return math.log1p(abs(t - seen[0][0])) if seen else 0.0
    if f.agg == "last_n_mean":
        v = v[-f.n:]
        return smooth(sum(v), len(v))
    now = max(t, latest) if latest is not None else t  # never up-weight a later event
    weights = [0.5 ** ((now - ts) / f.half_life) for ts, _ in seen]
    if f.agg == "decayed_count":
        return math.log1p(sum(weights))
    return smooth(sum(w * x for w, x in zip(weights, v)), sum(weights))
