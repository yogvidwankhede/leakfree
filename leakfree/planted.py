"""Ground truth for the detector: feature code with known leaks, and code without any.

Written with plain pandas, the way these bugs are usually written, so the validation does
not depend on this package's own engine.
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

DAY = 86_400


@dataclass(frozen=True)
class Case:
    name: str
    build: Callable  # build(full_events) -> feature function
    detectable: bool = True
    delay: int = 0


def as_features(f):
    return lambda full: lambda e: pd.DataFrame({"x": f(e)}, index=e.index)


def _ordered(e):
    return e.sort_values("ts", kind="stable")


def _past(e, key):
    """Correct: sum and count per (key, ts), accumulated, then shifted by one timestamp."""
    g = e.groupby([key, "ts"])["label"].agg(["sum", "count"])
    before = g.groupby(level=0).cumsum() - g
    j = e[[key, "ts"]].join(before, on=[key, "ts"])
    return j["sum"], j["count"]


def _past_mean(e, key="user"):
    s, c = _past(e, key)
    return (s + 5) / (c + 10)


# ---------------------------------------------------------------- leaks
def full_table_mean(e):
    return e.groupby("user")["label"].transform("mean")


def leave_one_out(e):
    g = e.groupby("item")["label"]
    return (g.transform("sum") - e["label"]) / (g.transform("count") - 1).clip(lower=1)


def cumsum_without_shift(e):
    o = _ordered(e)
    g = o.groupby("user")["label"]
    return (g.cumsum() / (g.cumcount() + 1)).reindex(e.index)


def shift_by_row_not_time(e):
    """Looks right, but rows that share a timestamp still see each other."""
    o = _ordered(e)
    s = o.groupby("user")["label"].cumsum() - o["label"]
    c = o.groupby("user").cumcount()
    return ((s + 5) / (c + 10)).reindex(e.index)


def same_day_bucket(e):
    return e.groupby([e["item"], e["ts"] // DAY])["label"].transform("mean")


def centered_window(e):
    o = _ordered(e)
    m = o.groupby("item")["label"].transform(lambda s: s.rolling(21, center=True, min_periods=1).mean())
    return m.reindex(e.index)


def total_popularity(e):
    return e.groupby("item")["item"].transform("size")


def prior_fitted_on_everything(e):
    s, c = _past(e, "user")
    return (s + 10 * e["label"].mean()) / (c + 10)


def training_period_snapshot(e, cut):
    g = e[e["ts"] < cut].groupby("item")["label"].mean()
    return e["item"].map(g).fillna(0.5)


def time_to_next_event(e):
    o = _ordered(e)
    return (o.groupby("user")["ts"].shift(-1) - o["ts"]).fillna(-1).reindex(e.index)


def backfilled_cold_start(e):
    s, c = _past(e, "item")
    return (s / c).where(c > 0, e.groupby("item")["label"].transform("mean"))


def sparse_self_leak(fraction):
    """Correct except on a random `fraction` of rows, which get their own label mixed in."""
    def f(e):
        chosen = ((e.index.to_numpy() * 2654435761) % 2**32) < fraction * 2**32
        return _past_mean(e) + chosen * e["label"] * 0.1
    return f


def _precomputed(full):
    table = full.groupby("item")["label"].mean()  # built once, outside the feature function
    return lambda e: pd.DataFrame({"x": e["item"].map(table)}, index=e.index)


LEAKS = (
    Case("full-table target mean", as_features(full_table_mean)),
    Case("leave-one-out over the whole table", as_features(leave_one_out)),
    Case("cumsum without shift", as_features(cumsum_without_shift)),
    Case("shift by row, not by time", as_features(shift_by_row_not_time)),
    Case("same-day bucket join", as_features(same_day_bucket)),
    Case("centered rolling window", as_features(centered_window)),
    Case("total popularity (no labels)", as_features(total_popularity)),
    Case("smoothing prior fitted on all rows", as_features(prior_fitted_on_everything)),
    Case("training-period snapshot", lambda full: as_features(
        lambda e: training_period_snapshot(e, int(full["ts"].quantile(0.8))))(full)),
    Case("time to the next event", as_features(time_to_next_event)),
    Case("cold start backfilled from the future", as_features(backfilled_cold_start)),
    Case("own label on 10% of rows", as_features(sparse_self_leak(0.1))),
    Case("label used before its one-day delay", as_features(_past_mean), delay=DAY),
    Case("lookup table built outside the function", _precomputed, detectable=False),
)


# ---------------------------------------------------------------- clean
def past_user_mean(e):
    return _past_mean(e, "user")


def past_item_count(e):
    return np.log1p(_past(e, "item")[1])


def left_closed_time_window(e):
    o = _ordered(e)
    w = o.set_index(pd.to_datetime(o["ts"], unit="s")).groupby("item")["label"]
    m = w.rolling("7D", closed="left").mean()
    key = pd.MultiIndex.from_arrays([o["item"], pd.to_datetime(o["ts"], unit="s")])
    m = m[~m.index.duplicated()]
    return pd.Series(m.reindex(key).to_numpy(), index=o.index).fillna(0.5).reindex(e.index)


def previous_day_bucket(e):
    day = e["ts"] // DAY
    table = e.groupby([e["item"], day + 1])["label"].mean()
    return pd.Series(table.reindex(pd.MultiIndex.from_arrays([e["item"], day])).to_numpy(),
                     index=e.index).fillna(0.5)


def account_age(e):
    return np.log1p(e["ts"] - e.groupby("user")["ts"].transform("min"))


def seconds_since_last(e):
    u = e[["user", "ts"]].drop_duplicates().sort_values(["user", "ts"])
    u["gap"] = u.groupby("user")["ts"].diff()
    return e[["user", "ts"]].merge(u, how="left", on=["user", "ts"])["gap"].fillna(-1).set_axis(e.index)


def request_hour(e):
    return (e["ts"] // 3600) % 24


CLEAN = tuple(Case(f.__name__.replace("_", " "), as_features(f)) for f in (
    past_user_mean, past_item_count, left_closed_time_window, previous_day_bucket,
    account_age, seconds_since_last, request_hour,
))
