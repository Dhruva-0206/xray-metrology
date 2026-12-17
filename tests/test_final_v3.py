import unittest
from unittest.mock import patch

import numpy as np

from src.final_v3_bank import GROUP, N, check
from src.final_v3_score import estimate, series
from src.acquisition_cost import components


class FinalEvaluationTests(unittest.TestCase):
    def test_holdout_ranges(self):
        check()
        self.assertEqual(N,400)
        self.assertEqual(GROUP,{"nominal":70000,"shift":71000})

    def test_reject_reused_cases(self):
        with patch.dict(GROUP,nominal=61000):
            with self.assertRaises(ValueError):
                check()

    def test_scene_weights(self):
        truth = np.array([[1,0,0,1]],bool)
        call = np.array([[1,0,1,0]],bool)
        c = components(truth,call,np.array([[15,16,20,25]]))
        out = series(c)
        self.assertAlmostEqual(out["cost"][0],1.54)
        self.assertEqual(out["views"][0],19)
        self.assertEqual(out["sensitivity"][0],.5)
        self.assertEqual(out["specificity"][0],.5)

    def test_paired_bootstrap(self):
        a = np.array([[0.,1.,3.],[5.,7.,9.]])
        b = a+np.array([[1.],[3.]])
        ix = np.random.default_rng(1).integers(3,size=(2,100,3))
        self.assertEqual(estimate(a-b,ix),dict(mean=-2,lo=-2,hi=-2))
        self.assertEqual(estimate(a[:1]-b[:1],ix[:1])["mean"],-1)
