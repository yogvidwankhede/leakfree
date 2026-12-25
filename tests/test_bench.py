import unittest

from leakfree import bench


class BenchTests(unittest.TestCase):
    def test_offline_online_and_parity_report(self):
        offline = bench.offline([2000])[0]
        self.assertEqual(2000, offline["rows"])
        self.assertGreater(offline["engine"]["rows_per_second"], 0)
        self.assertTrue(offline["pandas_baseline_agrees"])
        online = bench.online([2000])[0]
        self.assertGreaterEqual(online["get_p99_us"], online["get_p50_us"])
        self.assertEqual(0.0, online["max_offline_online_mismatch"])


if __name__ == "__main__":
    unittest.main()
