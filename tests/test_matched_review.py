import unittest
import numpy as np
from src.matched_review import preference, select, load
from src.score_review import outcomes


class MatchedReviewTests(unittest.TestCase):
    def test_costs(self):
        c=np.full((2,12),9.)
        c[0,7]=1
        c[1,8]=2
        np.testing.assert_array_equal(preference(c),[8,-7])
        np.testing.assert_array_equal(preference(c+100),preference(c))

    def test_identical_modalities(self):
        rng=np.random.default_rng(19)
        x=rng.random((4,32,4))
        x[:,:,1]=1
        x[:,:,3]=x[:,:,2]
        tie=np.tile(np.arange(32),(4,1))
        d=select(x,6,tie)
        self.assertTrue((d.sum(-1)==6).all())
        np.testing.assert_array_equal(d[:,1],d[:,2])
        np.testing.assert_array_equal(d[:,1],d[:,3])

    def test_contradiction(self):
        x=np.array([[.1,1.,1.,1.],[.9,1.,-2.,-2.],[.1,1.,0.,0.]])
        self.assertTrue(select(x,1,np.arange(3))[3,1])
        x[0,1]=.3
        self.assertTrue(select(x,1,np.arange(3))[:,0].all())

    def test_cohort_pairing(self):
        x=np.random.default_rng(9).random((2,5,64,4))
        x[...,1]=1.
        y=np.arange(64)%2
        d=select(x,8,np.broadcast_to(np.arange(64),x.shape[:-1]))
        m,a=outcomes(x,np.tile(y,(2,1,1)),d)
        self.assertEqual(m.shape,(2,5,4))
        for k in range(2):
            for s in range(5):
                mm,aa=outcomes(x[k,s],y,d[k,s])
                np.testing.assert_array_equal(mm,m[k,s])
                np.testing.assert_array_equal(aa,a[k,s])

    def test_refuse_unknown_arm(self):
        with self.assertRaises(ValueError):
            load("test")
