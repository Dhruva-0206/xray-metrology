import unittest
import numpy as np
from src.specificity import choose, crossfit, metrics


class SpecificityTests(unittest.TestCase):
    def test_equal_cutoff_is_positive(self):
        t, cap, m, a = choose(np.array([.5, .49]), np.array([True, False]), "baseline")
        self.assertEqual((t, cap, m, a), (.5, 0, 0, 0))

    def test_impossible(self):
        t, cap, m, _ = choose(np.array([-.01, .4]), np.array([True, False]), 10)
        self.assertIsNone(t)
        self.assertGreater(m, cap)

    def test_cap_and_gain(self):
        t, cap, m, a = choose(np.array([.6, .59]), np.array([True, False]), "baseline")
        self.assertEqual((t, cap, m, a), (.6, 0, 0, 0))

    def test_prevalence(self):
        result = metrics(.8, .9, .01)
        self.assertAlmostEqual(result["precision"], .008/.107)
        self.assertAlmostEqual(result["alarms"], 990)
        self.assertAlmostEqual(result["misses"], 20)

    def test_no_held_label_leakage(self):
        from src.cost_audit import folds
        groups = np.repeat(np.arange(40), 2)
        y = np.tile([True, False], 40)
        x = np.tile([.6, .59], 40)
        held = next(folds(groups))
        def run():
            return crossfit(x, y, groups, groups, "baseline", False)[1][0]["cutoff"]
        before = run()
        y[held] = ~y[held]
        self.assertEqual(run(), before)
