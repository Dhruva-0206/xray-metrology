import unittest
import numpy as np
from src.fit_surfaces import fit,templates,support


class FitTests(unittest.TestCase):
    def test_prior_balance(self):
        np.testing.assert_allclose(support(np.full((3,12),20.)),0,atol=1e-12)
        costs=np.zeros((2,12))
        costs[0,::4]=3
        costs[1,::4]=-3
        np.testing.assert_allclose(support(costs),[3,-3])

    def test_shapes(self):
        y,x=np.indices((128,128))
        a=(((x-47)**2+(y-64)**2<15**2)|((x-81)**2+(y-64)**2<15**2)).astype(float)
        edits,p=templates(a)
        self.assertLess(abs(p[5]-4),1.)
        self.assertEqual(p[-1],0)
        self.assertEqual(edits.shape,(12,128,128))
        self.assertTrue(np.all(edits[0::4]<=edits[1::4]))
        self.assertTrue(np.all(edits[1::4]<=edits[2::4]))
        np.testing.assert_array_equal(edits[:,0,:],np.zeros((12,128)))

    def test_empty_crop(self):
        with self.assertRaises(ValueError):
            fit(np.zeros((128,128)))
