"""Declarative point-in-time features with an offline (batch) and an online (streaming) engine.

A `Feature` says *what* to aggregate. `compute` answers it for a whole table at once and
`OnlineStore` answers it one request at a time; the tests hold both to the same definition.

The rule both follow: a feature read at time t sees events with ts < t - delay, so events
that share a timestamp never see each other. With `snapshot=s` the store is refreshed only
every s seconds, so the bound is rounded down to a multiple of s. A window is still measured
back from t, so one no longer than the delay holds nothing. Time is integer seconds and
averaged values must be finite.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

AGGREGATIONS = ("count", "mean", "recency", "age", "decayed_count", "decayed_mean", "last_n_mean")
DAY = 86_400
NEVER = float(np.log1p(10 * 365 * DAY))  # recency of a key with no history


@dataclass(frozen=True)
class Feature:
    """One aggregate over the earlier events that share `key` with the row.

    name        output column
    key         columns identifying the entity; () aggregates over everything
    agg         one of AGGREGATIONS; counts and time gaps are returned as log1p
    value       column being averaged
    window      only events with ts >= t - window (count and mean)
    half_life   exponential decay, in seconds (decayed_*)
    n           how many of the latest events (last_n_mean)
    delay       seconds before an event becomes visible, e.g. label delay
    snapshot    refresh interval of the serving store, in seconds
    prior, prior_weight   smoothing for the means: a fixed constant, never fitted on data
    explode     a key column holding a tuple of values; the result is averaged over them
    """

    name: str
    key: tuple
    agg: str
    value: str = "label"
    window: int = None
    half_life: float = None
    n: int = None
    delay: int = 0
    snapshot: int = None
    prior: float = 0.5
    prior_weight: float = 10.0
    explode: str = None

    def __post_init__(self):
        if self.agg not in AGGREGATIONS:
            raise ValueError(f"unknown aggregation {self.agg!r}")
        if self.agg.startswith("decayed") and not self.half_life:
            raise ValueError(f"{self.name}: {self.agg} needs half_life")
        if self.agg == "last_n_mean" and not self.n:
            raise ValueError(f"{self.name}: last_n_mean needs n")
        for setting in ("window", "half_life", "n", "snapshot"):
            if getattr(self, setting) is not None and getattr(self, setting) <= 0:
                raise ValueError(f"{self.name}: {setting} must be positive")
        if self.delay < 0:
            raise ValueError(f"{self.name}: a negative delay would read the future")
        if self.half_life and not self.agg.startswith("decayed"):
            raise ValueError(f"{self.name}: half_life applies to decayed_* only")
        if self.window and self.agg not in ("count", "mean"):
            raise ValueError(f"{self.name}: window applies to count and mean only")
        if self.explode and self.explode not in self.key:
            raise ValueError(f"{self.name}: explode column must be part of the key")

    def smooth(self, total, weight):
        return (total + self.prior * self.prior_weight) / (weight + self.prior_weight)


@dataclass(frozen=True)
class Visibility:
    """Which events a read may see. Anything but the default is a deliberate leak (see leaks.py).

    upper       "past": ts < t (the correct rule)
                "inclusive": ts <= t, so the row sees itself and its timestamp ties
                "day": everything up to the end of the row's calendar day
                "cutoff": everything before `cutoff`, whatever the row's own time
                "full": the whole table
    drop_self   remove the row's own event (queries must be the events themselves)
    """

    upper: str = "past"
    drop_self: bool = False
    cutoff: int = 0

    def bound(self, t, feature, end):
        """Exclusive upper time bound for reads at times `t`."""
        if self.upper == "past":
            u = t - feature.delay
            return u // feature.snapshot * feature.snapshot if feature.snapshot else u
        if self.upper == "inclusive":
            return t + 1
        if self.upper == "day":
            return (t // DAY + 1) * DAY
        if self.upper == "cutoff":
            return np.full_like(t, self.cutoff)
        if self.upper == "full":
            return np.full_like(t, end)
        raise ValueError(f"unknown visibility {self.upper!r}")


POINT_IN_TIME = Visibility()


def _require_finite(value, column):
    if not np.isfinite(value).all():
        raise ValueError(f"column {column!r} has missing or infinite values")


def _require_integer_time(frame):
    if not np.issubdtype(frame["ts"].dtype, np.integer):
        raise TypeError("ts must be an integer number of seconds")


def compute(features, events, queries=None, visibility=POINT_IN_TIME):
    """Feature values for every row of `queries` (default: the events themselves)."""
    queries_are_events = queries is None
    queries = events if queries_are_events else queries
    if visibility.drop_self and not queries_are_events:
        raise ValueError("drop_self needs queries to be the events")
    _require_integer_time(events)
    _require_integer_time(queries)
    out = {f.name: _column(f, events, queries, visibility) for f in features}
    return pd.DataFrame(out, index=queries.index)


def _column(f, events, queries, visibility):
    ev = events.reset_index(drop=True)
    qu = queries.reset_index(drop=True)
    if f.explode:
        ev, qu = ev.explode(f.explode), qu.explode(f.explode)
    row = qu.index.to_numpy()
    values = _asof(f, ev, qu, visibility)
    if not f.explode:
        return values
    return np.bincount(row, values) / np.bincount(row)


def _codes(key, ev, qu):
    if not key:
        return np.zeros(len(ev), np.int64), np.zeros(len(qu), np.int64)
    both = pd.concat([ev[list(key)], qu[list(key)]], ignore_index=True)
    codes = both.groupby(list(key), sort=False, dropna=False).ngroup().to_numpy(np.int64)
    return codes[: len(ev)], codes[len(ev) :]


def _asof(f, ev, qu, visibility):
    """Sort events by (key, ts), then answer every query with two binary searches."""
    ev_code, q_code = _codes(f.key, ev, qu)
    ev_ts = ev["ts"].to_numpy(np.int64)
    q_ts = qu["ts"].to_numpy(np.int64)
    t0 = int(min(ev_ts.min(), q_ts.min()))
    end = int(max(ev_ts.max(), q_ts.max())) + 1
    span = end - t0 + 1
    if (int(max(ev_code.max(), q_code.max())) + 1) * span >= 2**63:
        raise OverflowError("too many keys for this time span")

    order = np.lexsort((ev_ts, ev_code))  # stable: ties keep table order
    code, ts = ev_code[order], ev_ts[order]
    value = ev[f.value].to_numpy(float)[order]
    _require_finite(value, f.value)  # a running sum would carry it into every later key
    composite = code * span + (ts - t0)

    def position(bound):
        return np.searchsorted(composite, q_code * span + (np.clip(bound, t0, end) - t0))

    start = position(t0)
    hi = np.maximum(position(visibility.bound(q_ts, f, end)), start)
    lo = start
    if f.window:
        lo = np.minimum(position(q_ts - f.window), hi)

    self_pos = None
    if visibility.drop_self:
        self_pos = np.empty(len(order), np.int64)
        self_pos[order] = np.arange(len(order))

    def holds_self(a, b):
        if self_pos is None:
            return np.zeros(len(q_ts), bool)
        return (self_pos >= a) & (self_pos < b)

    def last_of_ts(a, b):
        """Timestamp of the newest event in [a, b), skipping the row itself."""
        p = b - 1
        if self_pos is not None:
            p = np.where(p == self_pos, p - 1, p)
        return np.where(p >= a, ts[np.clip(p, 0, len(ts) - 1)], 0), p >= a

    if f.agg == "recency":
        last, found = last_of_ts(start, hi)
        return np.where(found, np.log1p(np.abs(q_ts - last)), NEVER)

    if f.agg == "age":
        p = start if self_pos is None else np.where(start == self_pos, start + 1, start)
        found = p < hi
        first = ts[np.clip(p, 0, len(ts) - 1)]
        return np.where(found, np.log1p(np.abs(q_ts - first)), 0.0)

    if f.agg.startswith("decayed"):
        total, weight = _decayed_scan(code, ts, value, f.half_life)
        p = np.clip(hi - 1, 0, len(ts) - 1)
        any_seen = hi > start
        fade = 0.5 ** (np.maximum(q_ts - ts[p], 0) / f.half_life)
        s = np.where(any_seen, total[p] * fade, 0.0)
        c = np.where(any_seen, weight[p] * fade, 0.0)
        mine = holds_self(start, hi)
        if mine.any():
            own = 0.5 ** (np.where(mine, ts[p] - ts[self_pos], 0) / f.half_life) * fade
            s = np.where(mine, np.maximum(s - own * value[self_pos], 0.0), s)
            c = np.where(mine, np.maximum(c - own, 0.0), c)
        return np.log1p(c) if f.agg == "decayed_count" else f.smooth(s, c)

    if f.agg == "last_n_mean":
        lo = np.maximum(start, hi - f.n)
        if self_pos is not None:  # take one extra older event when the row is among the last n
            wider = np.maximum(start, hi - f.n - 1)
            lo = np.where(holds_self(wider, hi), wider, lo)

    running = np.concatenate([[0.0], np.cumsum(value)])
    total = running[hi] - running[lo]
    count = (hi - lo).astype(float)
    mine = holds_self(lo, hi)
    if mine.any():
        total = total - np.where(mine, value[self_pos], 0.0)
        count = count - mine
    return np.log1p(count) if f.agg == "count" else f.smooth(total, count)


def _decayed_scan(code, ts, value, half_life):
    """Per key, the decayed sum and weight as of each event (inclusive).

    A doubling prefix scan: after the pass with step k each position holds the last 2k events
    of its key. O(n log m) for the largest key size m, with no large exponentials to overflow.
    """
    total, weight = value.astype(float), np.ones(len(value))
    step = 1
    while step < len(value):
        i = step + np.flatnonzero(code[step:] == code[:-step])
        if not len(i):
            break
        fade = 0.5 ** ((ts[i] - ts[i - step]) / half_life)
        add_total, add_weight = total[i - step] * fade, weight[i - step] * fade
        total[i] += add_total
        weight[i] += add_weight
        step *= 2
    return total, weight


class _State:
    """Running aggregates for one (feature, key)."""

    __slots__ = ("pending", "bound", "clock", "count", "total", "recent", "first", "last",
                 "decayed_total", "decayed_weight")

    def __init__(self, f):
        self.pending = deque()  # ingested, not yet visible
        self.bound = self.clock = None
        self.count, self.total = 0, 0.0
        self.recent = deque(maxlen=f.n) if f.agg == "last_n_mean" else (deque() if f.window else None)
        self.first = self.last = None
        self.decayed_total = self.decayed_weight = 0.0

    def add(self, f, ts, value):
        if f.half_life:
            fade = 0.5 ** ((ts - self.last) / f.half_life) if self.last is not None else 0.0
            self.decayed_total = self.decayed_total * fade + value
            self.decayed_weight = self.decayed_weight * fade + 1.0
        self.first = ts if self.first is None else self.first
        self.last = ts
        self.count += 1
        self.total += value
        if self.recent is not None:
            self.recent.append((ts, value))

    def read(self, f, t):
        if f.agg == "recency":
            return NEVER if self.last is None else float(np.log1p(t - self.last))
        if f.agg == "age":
            return 0.0 if self.first is None else float(np.log1p(t - self.first))
        if f.half_life:
            fade = 0.5 ** ((t - self.last) / f.half_life) if self.last is not None else 0.0
            s, c = self.decayed_total * fade, self.decayed_weight * fade
            return float(np.log1p(c)) if f.agg == "decayed_count" else f.smooth(s, c)
        if f.window:
            while self.recent and self.recent[0][0] < t - f.window:
                self.total -= self.recent.popleft()[1]
                self.count -= 1
        if f.agg == "last_n_mean":
            return f.smooth(sum(v for _, v in self.recent), len(self.recent))
        return float(np.log1p(self.count)) if f.agg == "count" else f.smooth(self.total, self.count)


class OnlineStore:
    """Serves the same features from a stream.

    Feed it events in time order with `ingest`; `get` returns the features for a request at
    time `ts`. Reads are O(1) amortised. For each key, reads must not go back in time, and an
    event may not arrive after a read that should already have seen it.
    """

    def __init__(self, features):
        self.features = tuple(features)
        self._states = [{} for _ in self.features]

    def _keys(self, f, row):
        if not f.explode:
            return [tuple(row[c] for c in f.key)]
        return [tuple(v if c == f.explode else row[c] for c in f.key) for v in row[f.explode]]

    def _state(self, i, key):
        state = self._states[i].get(key)
        if state is None:
            state = self._states[i][key] = _State(self.features[i])
        return state

    @staticmethod
    def _time(row):
        ts = row["ts"]
        if isinstance(ts, (float, np.floating)):
            raise TypeError("ts must be an integer number of seconds")
        return int(ts)

    def ingest(self, event):
        ts = self._time(event)
        for f in self.features:  # before any state changes, so a bad event is not half ingested
            _require_finite(float(event[f.value]), f.value)
        for i, f in enumerate(self.features):
            for key in self._keys(f, event):
                state = self._state(i, key)
                late = state.bound is not None and ts < state.bound
                if late or (state.pending and ts < state.pending[-1][0]):
                    raise ValueError(f"{f.name}: event at {ts} arrived out of order")
                state.pending.append((ts, float(event[f.value])))

    def get(self, request):
        t = self._time(request)
        out = {}
        for i, f in enumerate(self.features):
            values = []
            for key in self._keys(f, request):
                state = self._state(i, key)
                if state.clock is not None and t < state.clock:
                    raise ValueError(f"{f.name}: read at {t} after a read at {state.clock}")
                state.clock = t
                state.bound = POINT_IN_TIME.bound(t, f, 0)
                while state.pending and state.pending[0][0] < state.bound:
                    state.add(f, *state.pending.popleft())
                values.append(state.read(f, t))
            out[f.name] = sum(values) / len(values)
        return out
