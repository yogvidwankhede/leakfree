"""Point-in-time features: each row sees only events strictly before its timestamp."""
import numpy as np
import pandas as pd


def past_stats(events, key, prefix, prior_mean, prior_weight=10.0):
    """Count and smoothed mean label per `key`, using strictly earlier timestamps only.

    Events sharing a timestamp never see each other.
    """
    g = events.groupby([key, "ts"], sort=True)["label"].agg(["sum", "count"])
    before = g.groupby(level=0).cumsum() - g
    joined = events[[key, "ts"]].join(before, on=[key, "ts"])
    return pd.DataFrame({
        f"{prefix}_count": np.log1p(joined["count"]),
        f"{prefix}_rate": (joined["sum"] + prior_mean * prior_weight) / (joined["count"] + prior_weight),
    }, index=events.index)


def leaky_stats(events, key, prefix, prior_mean, prior_weight=10.0):
    """The common mistake: aggregate over the whole table, including the future and the row itself."""
    g = events.groupby(key)["label"].agg(["sum", "count"])
    joined = events[[key]].join(g, on=key)
    return pd.DataFrame({
        f"{prefix}_count": np.log1p(joined["count"]),
        f"{prefix}_rate": (joined["sum"] + prior_mean * prior_weight) / (joined["count"] + prior_weight),
    }, index=events.index)


def build(events, maker, prior_mean):
    return pd.concat([maker(events, "user", "user", prior_mean),
                      maker(events, "item", "item", prior_mean)], axis=1)
