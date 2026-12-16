import unittest
import numpy as np
from src.interpret_bank import N,FIRST,split
from src.interpret_features import correction,forward,THETA,VISIBLE
from src.interpret_score import review,calibrate,TIE


class InterpretationTests(unittest.TestCase):
    def test_groups(self):
        self.assertGreater(FIRST,10159)
        self.assertEqual([split(i) for i in range(N)],["fit"]*240+["calibration"]*80+["evaluation"]*160)
        with self.assertRaises(ValueError):
            split(N)

    def test_sideband(self):
        mu = np.full((12,128,15),100.)
        obs = np.full((128,15),110.)
        obs[52:76] = 10000
        corrected,scale = correction(mu,obs)
        np.testing.assert_allclose(scale,1.1)
        np.testing.assert_allclose(corrected,110.)
        self.assertTrue((correction(mu,obs*10)[1]==1.25).all())

    def test_sparse_matches(self):
        a = np.zeros((12,128,128),dtype="f")
        a[1:,61:67,61:67] = 1.
        np.testing.assert_allclose(forward(a,.35,2000,THETA[VISIBLE]),forward(a,.35,2000)[:,:,VISIBLE])

    def test_calibration_isolated(self):
        rng = np.random.default_rng(31711)
        y = rng.random(1920)>.5
        x = rng.random(1920)
        p = calibrate(x,y)
        y[:960] = ~y[:960]
        y[1280:] = ~y[1280:]
        np.testing.assert_array_equal(p,calibrate(x,y))

    def test_review_override(self):
        y = np.arange(640)<320
        p = np.full(640,.1)
        np.testing.assert_array_equal(review(p,y,TIE,y.astype(float)),[256,0,1280])
        np.testing.assert_array_equal(review(p,y,TIE),review(p,y,TIE,p))
