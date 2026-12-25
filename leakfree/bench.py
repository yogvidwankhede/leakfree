"""Throughput and latency of the two engines on synthetic streams.

    python -m leakfree.bench        # writes results/bench.json

The offline baseline is the usual correct pandas idiom (group, accumulate, shift by one
timestamp, plus `rolling(closed="left")`), checked to give the same numbers.
"""
import argparse
import gc
import json
import platform
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

from . import synthetic
from .experiment import environment
from .features import DAY, Feature, OnlineStore, compute
from .detector import replay_mismatch

FEATURES = (
    Feature("u_count", ("user",), "count"),
    Feature("u_rate", ("user",), "mean"),
    Feature("i_count", ("item",), "count"),
    Feature("i_rate", ("item",), "mean"),
    Feature("i_rate_1d", ("item",), "mean", window=DAY),
)
EXTRA = (  # no short pandas equivalent; timed for the engine only
    Feature("u_recency", ("user",), "recency"),
    Feature("i_heat", ("item",), "decayed_count", half_life=7 * DAY),
    Feature("u_last20", ("user",), "last_n_mean", n=20),
)


def _events(n):
    return synthetic.events(n, users=max(n // 200, 10), items=max(n // 1000, 10))[
        ["user", "item", "ts", "label"]]


def pandas_baseline(events):
    out = {}
    for key, prefix in (("user", "u"), ("item", "i")):
        g = events.groupby([key, "ts"])["label"].agg(["sum", "count"])
        before = g.groupby(level=0).cumsum() - g
        j = events[[key, "ts"]].join(before, on=[key, "ts"])
        out[f"{prefix}_count"] = np.log1p(j["count"])
        out[f"{prefix}_rate"] = (j["sum"] + 5) / (j["count"] + 10)
    stamped = events.assign(time=pd.to_datetime(events["ts"], unit="s"))
    rolled = stamped.groupby("item").rolling("1D", on="time", closed="left")["label"]
    window = pd.DataFrame({"s": rolled.sum(), "c": rolled.count()}).reset_index()
    window = window.drop_duplicates(["item", "time"]).set_index(["item", "time"])
    j = stamped[["item", "time"]].join(window, on=["item", "time"]).fillna({"s": 0, "c": 0})
    out["i_rate_1d"] = (j["s"] + 5) / (j["c"] + 10)
    return pd.DataFrame(out, index=events.index)


def _timed(rows, function, repeats):
    best, result = float("inf"), None
    for _ in range(repeats):
        gc.collect()
        start = time.perf_counter()
        result = function()
        best = min(best, time.perf_counter() - start)
    return {"seconds": best, "rows_per_second": rows / best}, result


def offline(sizes, repeats=3):
    out = []
    for n in sizes:
        events = _events(n)
        engine, ours = _timed(n, lambda: compute(FEATURES, events), repeats)
        baseline, theirs = _timed(n, lambda: pandas_baseline(events), repeats)
        agrees = bool(np.allclose(ours[theirs.columns], theirs, atol=1e-9))
        del ours, theirs
        all_features, _ = _timed(n, lambda: compute(FEATURES + EXTRA, events), repeats)
        out.append({"rows": n, "engine": engine, "pandas_baseline": baseline,
                    "pandas_baseline_agrees": agrees, "engine_all_8_features": all_features})
        print(json.dumps(out[-1]), flush=True)
    return out


def online(sizes, probes=20_000):
    """Replay a stream: for every timestamp, ingest its events and then read their features.
    Ingesting first means the store itself has to enforce strictness."""
    features = FEATURES + EXTRA
    out = []
    for n in sizes:
        events = _events(n)
        records = events.to_dict("records")
        store = OnlineStore(features)
        stamps = events["ts"].to_numpy()
        edges = np.r_[0, np.flatnonzero(np.diff(stamps)) + 1, n]
        sample = set(np.random.default_rng(0).choice(n, min(probes, n), replace=False).tolist())
        latencies, rows = [], []
        start = time.perf_counter()
        for a, b in zip(edges[:-1], edges[1:]):
            for i in range(a, b):
                store.ingest(records[i])
            for i in range(a, b):
                if i in sample:
                    t0 = time.perf_counter_ns()
                    values = store.get(records[i])
                    latencies.append(time.perf_counter_ns() - t0)
                    rows.append((i, values))
                else:
                    store.get(records[i])
        seconds = time.perf_counter() - start
        served = pd.DataFrame([v for _, v in rows], index=[i for i, _ in rows])
        batch = compute(features, events).loc[served.index]
        mismatch = replay_mismatch(batch, served[batch.columns])
        out.append({
            "events": n,
            "keys": sum(len(s) for s in store._states),
            "events_per_second": n / seconds,
            "get_p50_us": float(np.quantile(latencies, 0.5) / 1e3),
            "get_p99_us": float(np.quantile(latencies, 0.99) / 1e3),
            "rows_compared": len(served),
            "max_offline_online_mismatch": float(max(mismatch.values())),
            "state_bytes": _state_bytes(features, records),
        })
        print(json.dumps(out[-1]), flush=True)
    return out


def _state_bytes(features, records):
    """Memory held by the store after ingesting and reading the whole stream."""
    tracemalloc.start()
    store = OnlineStore(features)
    for r in records:
        store.ingest(r)
        store.get(r)
    used = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    return used


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="results/bench.json")
    args = parser.parse_args(argv)
    payload = {
        "environment": {**environment(), "platform": platform.platform(terse=True)},
        "note": "single process, best of 3 offline; the machine was shared with other jobs",
        "offline": offline([100_000, 1_000_000, 10_000_000]),
        "online": online([100_000, 1_000_000]),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=1) + "\n")


if __name__ == "__main__":
    main()
