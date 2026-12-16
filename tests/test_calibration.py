import unittest
import numpy as np
from src.calibration_lock import cutoff, outcomes
from src.freeze import fit, predict
from src.refine import fit_predict


class CalibrationTests(unittest.TestCase):
    def test_positive_order_statistic(self):
        p = np.arange(22)/22
        y = np.arange(22)<21
        m = np.arange(22)==0
        self.assertEqual(cutoff(p,y,m),3/22)
        self.assertEqual(outcomes(y,p>=3/22,m)["misses"],2)

    def test_ties(self):
        p = np.ones(20)*.4
        y = np.ones(20,bool)
        self.assertEqual(cutoff(p,y,~y),.4)
        self.assertEqual(outcomes(y,p>=.4,~y)["misses"],0)

    def test_ineligible(self):
        y = np.ones(20,bool)
        with self.assertRaises(ValueError):
            cutoff(np.ones(20),y,y)

    def test_frozen_matches_development(self):
        x = np.random.default_rng(42).normal(size=(40,2))
        y = np.arange(40)%2==0
        valid = np.arange(40)<30
        p,_ = fit_predict(x,y,valid)
        np.testing.assert_allclose(p,predict(x,fit(x,y,valid)))
