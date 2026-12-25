import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

from leakfree.stats import WeightedAUC, bootstrap, cluster_weights, grouped_auc


class WeightedAUCTests(unittest.TestCase):
    def test_matches_sklearn_with_ties_and_weights(self):
        r = np.random.default_rng(0)
        y = r.integers(0, 2, 500)
        s = np.round(r.random(500) + 0.3 * y, 1)  # heavy score ties
        w = r.integers(0, 4, 500).astype(float)
        self.assertAlmostEqual(roc_auc_score(y, s, sample_weight=w), WeightedAUC(y, s)(w), places=12)
        self.assertAlmostEqual(roc_auc_score(y, s), WeightedAUC(y, s)(), places=12)

    def test_grouped_auc_averages_users_with_both_classes(self):
        y = np.array([1, 0, 1, 0, 1, 1])
        s = np.array([0.9, 0.1, 0.2, 0.8, 0.5, 0.6])
        user = np.array([1, 1, 2, 2, 3, 3])
        self.assertAlmostEqual(0.5, grouped_auc(y, s, user))


class BootstrapTests(unittest.TestCase):
    def test_cluster_weights_move_whole_clusters(self):
        cluster = np.array([7, 7, 7, 9, 9, 4])
        w = next(cluster_weights([cluster], 1, seed=3))
        self.assertEqual(1, len(set(w[:3])))
        self.assertEqual(1, len(set(w[3:5])))

    def test_clustered_interval_is_wider_when_rows_are_correlated(self):
        r = np.random.default_rng(1)
        user = np.repeat(np.arange(60), 200)
        skill = r.normal(0, 1.5, 60)[user]  # how well the score works differs by user
        y = r.integers(0, 2, len(user))
        s = skill * (2 * y - 1) + r.normal(0, 2, len(user))
        row = bootstrap(y, {"m": s}, [np.arange(len(y))], n=200)["m"]
        by_user = bootstrap(y, {"m": s}, [user], n=200)["m"]
        self.assertGreater(by_user[1] - by_user[0], 3 * (row[1] - row[0]))

    def test_differences_are_paired(self):
        r = np.random.default_rng(2)
        y = r.integers(0, 2, 2000)
        s = r.random(2000) + y
        ci = bootstrap(y, {"a": s, "b": s}, [np.arange(2000)], n=50, pairs=[("a", "b")])
        self.assertEqual([0.0, 0.0], ci["a-b"])


if __name__ == "__main__":
    unittest.main()
