"""Black-box leakage detection by perturbation.

A point-in-time feature of a row may depend on events strictly before that row (minus any
availability delay) and on the request itself. So: change something the row must not see,
recompute, and compare. The feature function is only called, never inspected.

    own_label  flip the outcome columns of one row; its own features must not move
    same_time  delete the other events at its timestamp (and within `delay` before it)
    future     delete every later event; no row at or before the cut may move

Limits. A probe is a sample: a leak that touches a fraction p of rows is missed by k
independent row probes with probability (1-p)^k. Anything computed outside the function
(a lookup table built once from all the data) is invisible to it; `replay_mismatch` against
logged serving values is the check for that and for stale or delayed pipelines.
"""
import numpy as np
import pandas as pd

KINDS = ("own_label", "same_time", "future")


def detect(features, events, probes=50, delay=0, outcomes=("label", "rating"), seed=0, rtol=1e-9):
    """`features(events) -> DataFrame` aligned to `events`. Returns one row per column:
    which probes moved it, and the 1-based probe at which it was first flagged."""
    events = events.reset_index(drop=True)
    base = features(events)
    if _moved(base, features(events), rtol).any(axis=None):
        raise ValueError("feature function is not deterministic; perturbation cannot test it")
    outcomes = [c for c in outcomes if c in events.columns]
    flags = pd.DataFrame(False, index=base.columns, columns=list(KINDS))
    first = pd.Series(np.nan, index=base.columns)
    rows = np.random.default_rng(seed).integers(0, len(events), probes)
    ts = events["ts"].to_numpy()

    def record(kind, moved, probe):
        hit = moved.any(axis=0)
        flags.loc[hit, kind] = True
        first.loc[hit & first.isna()] = probe

    for k, i in enumerate(rows, start=1):
        t = ts[i]
        flipped = events.copy()
        for c in outcomes:
            flipped.loc[i, c] = _other(events[c], i)
        record("own_label", _moved(base.loc[[i]], features(flipped).loc[[i]], rtol), k)

        hidden = (ts >= t - delay) & (ts <= t)
        hidden[i] = False
        if hidden.any():
            record("same_time", _moved(base.loc[[i]], features(events[~hidden]).loc[[i]], rtol), k)

        past = events[ts <= t]
        if len(past) < len(events):
            record("future", _moved(base.loc[past.index], features(past).loc[past.index], rtol), k)

    flags["flagged"] = flags[list(KINDS)].any(axis=1)
    flags["first_probe"] = first
    return flags


def _other(column, i):
    """A clearly different outcome value: 0/1 flips, otherwise jump to the far end."""
    low, high = column.min(), column.max()
    return high if column.iloc[i] == low else low


def _moved(a, b, rtol):
    x, y = a.to_numpy(float), b[a.columns].to_numpy(float)
    return pd.DataFrame(~np.isclose(x, y, rtol=rtol, atol=1e-12, equal_nan=True),
                        index=a.index, columns=a.columns)


def replay_mismatch(offline, served, rtol=1e-9):
    """Share of rows, per column, where the training value differs from the served value."""
    return _moved(offline, served, rtol).mean(axis=0).to_dict()
