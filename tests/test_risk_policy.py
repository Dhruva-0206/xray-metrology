import unittest
import numpy as np
from src.risk_policy import allocate


class RiskTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(123)
        self.x=rng.normal(size=(40,4))
        self.x[:,0]=np.linspace(.1,.9,40)
        self.x[:,1]=1.
        self.tie=rng.permutation(40)

    def test_budget(self):
        d=allocate(self.x,8,self.tie)
        np.testing.assert_array_equal(d.sum(1),[8]*8)
        np.testing.assert_array_equal(d[2:,:20].sum(1),[6,4,2,6,4,2])
        np.testing.assert_array_equal(d[2:5,:20],d[5:,:20])

    def test_mandatory_first(self):
        self.x[:4,1]=.3
        d=allocate(self.x,8,self.tie)
        self.assertTrue(d[:,:4].all())
        np.testing.assert_array_equal(d[2:5,:20].sum(1),[7,6,5])
        with self.assertRaises(ValueError):
            allocate(self.x,3,self.tie)

    def test_spill_and_extremes(self):
        for score in (.2,.9):
            self.x[:,0]=score
            for q in (0,7,40):
                self.assertTrue((allocate(self.x,q,self.tie).sum(1)==q).all())

    def test_batching(self):
        b=np.stack([self.x,self.x[::-1]])
        result=allocate(b,8,self.tie)
        for i in range(2):
            np.testing.assert_array_equal(allocate(b[i],8,self.tie),result[i])

    def test_blind_to_count_for_image_controls(self):
        d=allocate(self.x,8,self.tie)
        self.x[:,3]*=-1
        e=allocate(self.x,8,self.tie)
        np.testing.assert_array_equal(d[[0,5,6,7]],e[[0,5,6,7]])

    def test_invalid(self):
        for q in (-1,41,2.5):
            with self.assertRaises(ValueError):
                allocate(self.x,q,self.tie)
        self.x[0,2]=np.nan
        with self.assertRaises(ValueError):
            allocate(self.x,8,self.tie)
