"""Synthetic rating streams with skewed popularity, for tests, CI and benchmarks."""
import numpy as np
import pandas as pd

GENRES = [("drama",), ("comedy",), ("action",), ("comedy", "drama"), ("action", "drama")]


def events(n, users=1000, items=500, seed=0, span=None):
    """`n` events sorted by time. Users and items have Zipf-like popularity and their own
    taste for high ratings, so history is informative. About one second in three holds
    several events."""
    r = np.random.default_rng(seed)
    user = _zipf(r, users, n)
    item = _zipf(r, items, n)
    ts = np.sort(r.integers(0, span or n * 40, n))
    ts = ts // 60 * 60
    logit = r.normal(0, 0.8, users)[user] + r.normal(0, 0.8, items)[item] + 0.3
    label = (r.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int64)
    return pd.DataFrame({
        "user": user, "item": item, "ts": ts, "label": label,
        "rating": np.where(label == 1, 4, 2),
        "gender": r.integers(0, 2, users)[user],
        "age": r.choice([18, 25, 35, 45], users)[user],
        "year": r.integers(1950, 2001, items)[item],
        "genres": pd.Series(GENRES, dtype=object).iloc[item % len(GENRES)].to_numpy(),
    })


def _zipf(r, k, n):
    p = 1 / np.arange(1, k + 1) ** 0.8
    return r.choice(k, n, p=p / p.sum())
