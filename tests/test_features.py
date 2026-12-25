import unittest

import pandas as pd

from leakfree.features import leaky_stats, past_stats

EVENTS = pd.DataFrame({"user": [1, 1, 1, 1, 2], "ts": [1, 2, 2, 3, 2], "label": [1, 0, 1, 1, 0]})


class PointInTimeTests(unittest.TestCase):
    def test_counts_only_strictly_earlier_events(self):
        f = past_stats(EVENTS, "user", "u", prior_mean=0.5, prior_weight=0.0)
        self.assertEqual([0, 1, 1, 3, 0], [round(2.718281828459045 ** x - 1) for x in f["u_count"]])
        self.assertAlmostEqual(2 / 3, f["u_rate"].iloc[3])

    def test_changing_the_future_does_not_change_past_features(self):
        changed = EVENTS.copy()
        changed.loc[3, "label"] = 0
        a = past_stats(EVENTS, "user", "u", 0.5)
        b = past_stats(changed, "user", "u", 0.5)
        pd.testing.assert_frame_equal(a, b)

    def test_the_leaky_version_does_change(self):
        changed = EVENTS.copy()
        changed.loc[3, "label"] = 0
        self.assertNotEqual(leaky_stats(EVENTS, "user", "u", 0.5)["u_rate"].iloc[0],
                            leaky_stats(changed, "user", "u", 0.5)["u_rate"].iloc[0])


if __name__ == "__main__":
    unittest.main()
