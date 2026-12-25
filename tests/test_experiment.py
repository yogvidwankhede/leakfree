import tempfile
import unittest
from pathlib import Path

import numpy as np

from leakfree import catalog, config, experiment
from leakfree.synthetic import events as synthetic

EVENTS = synthetic(6000, users=150, items=100, seed=1)
SMALL = {"models": {"logistic": {"type": "logistic"}}, "n_boot": 50}


class ConfigTests(unittest.TestCase):
    def test_committed_configs_load(self):
        for path in (Path(__file__).resolve().parent.parent / "configs").glob("*.json"):
            config.load(path)

    def test_unknown_keys_models_and_scenarios_are_errors(self):
        for bad in ({"n_bots": 1}, {"models": {"m": {"type": "svm"}}}, {"scenarios": ["nope"]},
                    {"feature_families": ["nope"]}, {"jobs": ["nope"]}):
            with self.assertRaises(ValueError):
                config.make(bad)

    def test_a_scenario_can_be_declared_in_the_config(self):
        cfg = config.make({**SMALL, "scenarios": [
            "full_table", {"name": "hour_late", "serving": {"delay": 3600}}]})
        out = experiment.leakage(EVENTS, cfg)
        self.assertEqual({"full_table", "hour_late"}, set(out["scenarios"]))


class ShippedConfigTests(unittest.TestCase):
    def test_every_config_in_the_repository_is_valid(self):
        paths = sorted((Path(__file__).resolve().parents[1] / "configs").glob("*.json"))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(config=path.name):
                cfg = config.load(path)
                self.assertTrue(config.scenarios_of(cfg, cutoff=0, label_rate=0.5))
                self.assertTrue(config.features_of(cfg))


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.cfg = config.make({**SMALL, "predictions_dir": cls.tmp.name})
        cls.out = experiment.leakage(EVENTS, cls.cfg)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_every_scenario_is_reported_with_intervals(self):
        self.assertEqual({s.name for s in catalog.SCENARIOS}, set(self.out["scenarios"]))
        for result in self.out["scenarios"].values():
            r = result["logistic"]
            self.assertAlmostEqual(r["inflation"], r["auc"]["offline"] - r["auc"]["production"])
            self.assertLessEqual(*r["inflation_ci"])

    def test_raw_predictions_reproduce_the_reported_numbers(self):
        from sklearn.metrics import roc_auc_score
        saved = np.load(Path(self.tmp.name, "leakage_full_table_logistic.npz"))
        self.assertAlmostEqual(
            self.out["scenarios"]["full_table"]["logistic"]["auc"]["offline"],
            roc_auc_score(saved["y"], saved["offline"]), places=6)

    def test_the_same_config_gives_the_same_numbers(self):
        cfg = config.make({**SMALL, "scenarios": ["full_table"]})
        self.assertEqual(experiment.leakage(EVENTS, cfg), experiment.leakage(EVENTS, cfg))

    def test_full_table_leak_inflates(self):
        self.assertGreater(self.out["scenarios"]["full_table"]["logistic"]["inflation"], 0.01)

    def test_families_cover_the_configured_families(self):
        fam = experiment.families(EVENTS, config.make({**SMALL, "n_boot": 20}))
        self.assertEqual(set(catalog.FAMILIES), set(fam["without"]))
        self.assertEqual(set(catalog.FAMILIES), set(fam["leaking_only"]))

    def test_the_split_point_is_a_time_so_no_timestamp_is_on_both_sides(self):
        cut = experiment.time_split(EVENTS, 0.8)
        self.assertLess(EVENTS["ts"].iloc[cut - 1], EVENTS["ts"].iloc[cut])


if __name__ == "__main__":
    unittest.main()
