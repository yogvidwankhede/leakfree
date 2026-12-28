import unittest

import numpy as np
import pandas as pd

from leakfree.features import DAY, Feature, OnlineStore, Visibility, compute
from tests.oracle import FEATURES, brute, random_events


class OfflineTests(unittest.TestCase):
    def test_every_feature_matches_the_definition(self):
        events = random_events(0, n=250)
        got = compute(FEATURES, events)
        for f in FEATURES:
            want = [brute(f, events, row) for row in events.to_dict("records")]
            np.testing.assert_allclose(got[f.name], want, atol=1e-9, err_msg=f.name)

    def test_queries_need_not_be_events(self):
        events = random_events(1, n=200)
        queries = random_events(2, n=50, span=3000)
        queries.loc[0, "user"] = 99  # never seen
        got = compute(FEATURES, events, queries)
        for f in FEATURES:
            want = [brute(f, events, row) for row in queries.to_dict("records")]
            np.testing.assert_allclose(got[f.name], want, atol=1e-9, err_msg=f.name)

    def test_row_order_and_index_are_preserved(self):
        events = random_events(3, n=100)
        shuffled = events.sample(frac=1, random_state=0)
        a = compute([Feature("u", ("user",), "count")], events)
        b = compute([Feature("u", ("user",), "count")], shuffled)
        pd.testing.assert_frame_equal(a, b.sort_index())

    def test_rejects_non_integer_time_and_unknown_aggregation(self):
        events = random_events(0, n=10)
        with self.assertRaises(TypeError):
            compute(FEATURES[:1], events.assign(ts=events["ts"] + 0.5))
        with self.assertRaises(ValueError):
            Feature("x", ("user",), "median")
        with self.assertRaises(ValueError):
            Feature("x", ("user",), "decayed_count")  # needs half_life


class UnsafeInputTests(unittest.TestCase):
    """Settings and values that would quietly break point-in-time or offline/online parity."""

    def test_rejects_settings_that_read_the_future_or_split_the_engines(self):
        bad = [
            dict(agg="count", delay=-60),  # would see events after the read
            dict(agg="count", window=0), dict(agg="count", window=-5),
            dict(agg="count", snapshot=0), dict(agg="count", snapshot=-60),
            dict(agg="last_n_mean", n=-1),
            dict(agg="decayed_mean", half_life=-60),
            dict(agg="mean", half_life=60),  # the online store would decay it, compute would not
        ]
        for settings in bad:
            with self.subTest(**settings), self.assertRaises(ValueError):
                Feature("x", ("user",), **settings)

    def test_rejects_a_missing_value_in_both_engines(self):
        # one missing value used to turn every later key's offline mean into NaN
        events = pd.DataFrame({"user": [1, 2], "ts": [0, 10], "label": [np.nan, 1.0]})
        feature = Feature("m", ("user",), "mean")
        with self.assertRaises(ValueError):
            compute([feature], events)
        with self.assertRaises(ValueError):
            OnlineStore([feature]).ingest(events.to_dict("records")[0])

    def test_online_store_rejects_fractional_time_like_compute(self):
        store = OnlineStore([Feature("u", ("user",), "count")])
        with self.assertRaises(TypeError):
            store.ingest({"user": 1, "ts": 5.5, "label": 1})
        with self.assertRaises(TypeError):
            store.get({"user": 1, "ts": 5.5})


class LeakyVisibilityTests(unittest.TestCase):
    """The leaks measured in the experiments must be exactly the leaks they are named after."""

    def test_each_visibility_matches_its_definition(self):
        events = random_events(4, n=150, span=3 * DAY)
        events["ts"] = events["ts"] // 2000 * 2000  # ties, spread over three days
        end = int(events["ts"].max()) + 1
        bounds = {
            "inclusive": lambda t: t + 1,
            "day": lambda t: (t // DAY + 1) * DAY,
            "cutoff": lambda t: DAY,
            "full": lambda t: end,
        }
        features = [f for f in FEATURES if not (f.delay or f.snapshot)]
        for upper, upper_of in bounds.items():
            for drop_self in (False, True):
                got = compute(features, events, visibility=Visibility(upper, drop_self, DAY))
                for f in features:
                    want = [brute(f, events, row, upper_of, i if drop_self else None)
                            for i, row in enumerate(events.to_dict("records"))]
                    np.testing.assert_allclose(got[f.name], want, atol=1e-9,
                                               err_msg=f"{upper} {drop_self} {f.name}")


class OnlineParityTests(unittest.TestCase):
    def test_streaming_replay_equals_offline_batch(self):
        for seed in range(5):
            events = random_events(seed, n=600, span=1500)
            offline = compute(FEATURES, events)
            store = OnlineStore(FEATURES)
            records = events.to_dict("records")
            rows = []
            # Ingest each event *before* reading its features: strictness must come from the
            # store, not from the caller remembering to read first.
            for _, group in events.groupby("ts", sort=True):
                for i in group.index:
                    store.ingest(records[i])
                rows += [store.get(records[i]) for i in group.index]
            online = pd.DataFrame(rows, index=events.index)
            np.testing.assert_allclose(online[offline.columns], offline, atol=1e-9)

    def test_online_reads_are_monotonic_in_time(self):
        store = OnlineStore([Feature("u", ("user",), "count")])
        store.ingest({"user": 1, "ts": 5, "label": 1})
        store.get({"user": 1, "ts": 10})
        with self.assertRaises(ValueError):
            store.get({"user": 1, "ts": 9})
        with self.assertRaises(ValueError):
            store.ingest({"user": 1, "ts": 8, "label": 1})  # arrives after it was needed


if __name__ == "__main__":
    unittest.main()
