import unittest

from leakfree import planted
from leakfree.detector import detect, replay_mismatch
from leakfree.features import Feature, Visibility, compute
from leakfree.synthetic import events as synthetic
from tests.oracle import FEATURES, random_events

EVENTS = synthetic(4000, users=80, items=60, seed=0)


class PlantedLeakTests(unittest.TestCase):
    def test_every_planted_leak_is_flagged_except_the_documented_blind_spot(self):
        for case in planted.LEAKS:
            found = detect(case.build(EVENTS), EVENTS, probes=40, delay=case.delay)
            self.assertEqual(case.detectable, bool(found["flagged"].any()), case.name)

    def test_no_clean_feature_is_flagged(self):
        for case in planted.CLEAN:
            found = detect(case.build(EVENTS), EVENTS, probes=40, delay=case.delay)
            self.assertFalse(found["flagged"].any(), f"{case.name}\n{found}")

    def test_the_engine_itself_passes(self):
        events = random_events(0, n=1500, span=4000)
        found = detect(lambda e: compute(FEATURES, e), events, probes=25)
        self.assertEqual([], list(found.index[found["flagged"]]))

    def test_diagnosis_names_the_kind_of_leak(self):
        u = [Feature("u", ("user",), "mean")]
        inclusive = lambda e: compute(u, e, visibility=Visibility("inclusive"))
        found = detect(inclusive, EVENTS, probes=40).loc["u"]
        self.assertTrue(found["own_label"])
        self.assertFalse(found["future"])
        full = lambda e: compute(u, e, visibility=Visibility("full", drop_self=True))
        found = detect(full, EVENTS, probes=40).loc["u"]
        self.assertFalse(found["own_label"])
        self.assertTrue(found["future"])

    def test_nondeterministic_features_are_rejected(self):
        import numpy as np
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            detect(lambda e: e[["ts"]] + rng.random((len(e), 1)), EVENTS, probes=2)


class ReplayTests(unittest.TestCase):
    def test_replay_finds_a_stale_serving_store(self):
        fresh = compute([Feature("u", ("user",), "count")], EVENTS)
        stale = compute([Feature("u", ("user",), "count", snapshot=86400)], EVENTS)
        self.assertEqual(0.0, replay_mismatch(fresh, fresh)["u"])
        self.assertGreater(replay_mismatch(fresh, stale)["u"], 0.1)


if __name__ == "__main__":
    unittest.main()
