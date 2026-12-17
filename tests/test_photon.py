import unittest
import numpy as np

from src.photon_bank import ARMS, GROUPS, N, VISIBLE, repeats, validate
from src.photon_score import costs


class PhotonTests(unittest.TestCase):
    def test_budget(self):
        for f in (2000,20000):
            self.assertAlmostEqual(15*(f+2*f/3),25*f)
        self.assertEqual(N%40,0)
        self.assertGreaterEqual(min(GROUPS.values()),102000)
        self.assertEqual(len(set(k for start in GROUPS.values() for k in range(start,start+N))),2*N)

    def test_repeat_balance(self):
        counts = np.concatenate([repeats(i) for i in range(15)])
        np.testing.assert_array_equal(np.bincount(counts,minlength=120)[VISIBLE],np.full(15,10))

    def test_invalid_repeat(self):
        ids = np.r_[VISIBLE,np.setdiff1d(np.arange(120),VISIBLE)[:10]]
        a = np.tile(ids,(1,len(ARMS),1))
        a[:,:2,15:] = -1
        a[:,2,15:] = repeats(0)
        validate(a)
        a[:,2,15] = 1
        with self.assertRaises(ValueError):
            validate(a)

    def test_cost(self):
        y = np.array([[True,False]])
        calls = np.array([[[False,True],[False,True]]])
        _,_,loss = costs(y,calls)
        np.testing.assert_array_equal(loss.sum(1),[[5,1]])
