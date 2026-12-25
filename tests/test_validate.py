import unittest

from leakfree import validate
from leakfree.synthetic import events as synthetic

EVENTS = synthetic(3000, users=60, items=50, seed=2)


class ValidationTests(unittest.TestCase):
    def test_confusion_counts_cover_every_case(self):
        out = validate.cases(EVENTS, probes=20)
        self.assertEqual(out["summary"]["leaks"], len([c for c in out["cases"] if c["leak"]]))
        self.assertEqual(0, out["summary"]["false_positives"])
        self.assertIn("univariate_auc", out["cases"][0])

    def test_power_is_compared_with_the_sampling_bound(self):
        curve = validate.power(EVENTS, fractions=(0.3,), probes=10, seeds=20)[0]
        self.assertEqual(curve["k"][-1], 10)
        self.assertAlmostEqual(1 - 0.7**10, curve["theory"][-1])
        self.assertLess(abs(curve["detected"][-1] - curve["theory"][-1]), 0.25)


if __name__ == "__main__":
    unittest.main()
