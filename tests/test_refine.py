import unittest
import numpy as np
from src.refine import fit_predict, review_mass
from src.fics_register import register
from src.refine_checks import paired


class RefinementTests(unittest.TestCase):
    def test_training_only(self):
        x = np.arange(40.).reshape(-1,1)
        fit = x[:,0] < 30
        y = x[:,0] >= 10
        p,t = fit_predict(x,y,fit)
        self.assertLessEqual((p[y & fit] < t).sum(),2)
        x[~fit] = -999
        y[~fit] = False
        q,u = fit_predict(x,y,fit)
        np.testing.assert_allclose(p[fit],q[fit])
        self.assertAlmostEqual(t,u)

    def test_review(self):
        w = np.full(10,100)
        must = np.arange(10)==0
        d = review_mass(w,np.full(10,.5),~must,must,.01,2,64,np.arange(10))
        np.testing.assert_array_equal(d,w*must)
        with self.assertRaises(ValueError):
            review_mass(w,np.full(10,.5),~must,must,.01,2,32,np.arange(10))

    def test_translation(self):
        a = np.random.default_rng(1).normal(size=(110,200))
        b = np.roll(a,(3,-2),axis=(0,1))
        dx,dy,ncc = register(a,b,100,55)
        self.assertEqual((dx,dy),(-2,3))
        self.assertAlmostEqual(ncc,1)

    def test_flat(self):
        a = np.ones((110,200))
        self.assertEqual(register(a,a,100,55),(0,0,0))

    def test_constant_difference(self):
        np.testing.assert_array_equal(paired(np.ones((5,40,2))),np.full((2,2),40))
