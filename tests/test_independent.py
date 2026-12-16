import unittest
import numpy as np
from src.independent_eval import paired,select,TIE,review_mass


class IndependentTests(unittest.TestCase):
    def test_exact_capacity(self):
        p = np.linspace(.01,.99,640)
        c = p>.6
        m = p<.02
        mask = select(p,c,m,TIE)
        self.assertEqual(mask.sum(),64)
        self.assertTrue(mask[m].all())
        np.testing.assert_array_equal(500*mask,review_mass(np.full(640,500),p,c,m,.5,5,64,TIE))

    def test_tie(self):
        m = np.zeros(640,bool)
        np.testing.assert_array_equal(select(np.ones(640),m,m,TIE),TIE<64)

    def test_infeasible(self):
        m = np.ones(640,bool)
        with self.assertRaises(ValueError):
            select(m.astype(float),m,m,TIE)

    def test_paired_direction_and_counts(self):
        y = np.arange(640)%2==0
        c = np.zeros((5,2,640),bool)
        c[:,0] = True
        p = c.astype(float)
        # Force a common review priority on the 8 positives of every scene.
        p[:,0,y] = .5
        p[:,1,y] = .1
        interval = paired(p,c,np.zeros_like(c),y,draws=53)
        np.testing.assert_array_equal(interval,[[-256,320],[-256,320]])

    def test_identical(self):
        y = np.arange(640)%2==0
        p = np.broadcast_to(np.linspace(.01,.99,640),(5,2,640))
        np.testing.assert_array_equal(paired(p,p>.25,p<.02,y,draws=51),np.zeros((2,2)))
