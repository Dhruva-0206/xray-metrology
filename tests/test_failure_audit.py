import unittest
import numpy as np
import torch
from src.failure_gpu import costs, shift
from src.failure_audit import perturbations, stats


class FailureAuditTests(unittest.TestCase):
    def test_shift_no_wrap(self):
        x=torch.tensor([1.,3.,9.])
        torch.testing.assert_close(shift(x,1),torch.tensor([1.,2.,6.]))
        torch.testing.assert_close(shift(x,-1),torch.tensor([2.,6.,9.]))

    def test_likelihood(self):
        raw=torch.tensor([[[[5.]]]])
        mu=torch.tensor([4.,5.,4.,3.]).reshape(1,4,1,1)
        delta=costs(mu,raw)[0]
        self.assertLess(delta[0],0)
        self.assertAlmostEqual(delta[1].item(),0)
        self.assertGreater(delta[2],0)

    def test_width_restriction(self):
        c=np.array([[5,2,7,1,8,9]])
        self.assertEqual([int(s[0]) for _,s,_ in perturbations({"replay":c})],[1,4,-2])

    def test_miss_partition(self):
        r=stats(np.array([1,1,0,0],bool),np.array([0,0,1,1],bool),
                np.array([1,0,1,0],bool))
        for k in ("caught_misses","caught_alarms","misses","alarms"):
            self.assertEqual(r[k],1)
