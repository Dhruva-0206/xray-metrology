import unittest

import numpy as np

from src.sensitivity_bank import SETS, contrast, saddle
from src.sensitivity_score import cutoff, outcomes, BLOCKS
from src.stopping_bank import GROUPS


class SensitivityTests(unittest.TestCase):
    def test_disjoint(self):
        ids = [k for groups in (SETS,GROUPS) for a,n in groups.values() for k in range(a,a+n)]
        self.assertEqual(len(ids),len(set(ids)))

    def test_cutoff(self):
        for x in (np.ones(16),np.arange(16),np.array([1,2,3,4,5,6,7,7])):
            self.assertLessEqual((x>=cutoff(x)).sum(),len(x)//8)
        self.assertEqual((np.arange(16)>=cutoff(np.arange(16))).sum(),2)

    def test_grouped_errors(self):
        y = np.array([1,0,1,0,0,1,0,1],bool)
        np.testing.assert_array_equal(outcomes(np.zeros(8,bool),y),[[2,0],[2,0]])
        np.testing.assert_array_equal(outcomes(y,y),np.zeros((2,2)))

    def test_signature_trend(self):
        mu = np.full((12,128,25),100.)
        mu[[1,5,9],62:66] -= 10
        raw = mu[0].copy()
        self.assertAlmostEqual(contrast(mu,raw)[0],0)
        self.assertAlmostEqual(contrast(mu,raw+np.arange(128)[:,None])[0],0)
        self.assertGreater(contrast(mu,mu[1])[0],0)

    def test_feature_layout(self):
        p = [64,64,0,1,0,2,0,0,0,0]
        features = saddle(np.ones((128,128)),p)
        self.assertEqual(len(features),9)
        self.assertEqual(set(BLOCKS["shape"])&set(BLOCKS["count"]),set(BLOCKS["basic"]))
        self.assertEqual(set(BLOCKS["shape"])|set(BLOCKS["count"]),set(BLOCKS["full"]))
