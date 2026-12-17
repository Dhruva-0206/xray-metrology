import unittest

import numpy as np

from src.adaptive import POLICIES, VISIBLE, replay
from src.adaptive_score import online_stop, stop


class ControllerTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(91)
        self.mu = rng.uniform(1,10,(12,5,120))
        self.bank = rng.poisson(self.mu[0])
        self.order = rng.permutation(np.setdiff1d(np.arange(120),VISIBLE))

    def run_policy(self,name,bank,halt=None):
        reads = []

        def read(j):
            reads.extend(np.atleast_1d(j))
            return bank[:,j]

        _,path = replay(name,np.sqrt(self.mu),self.mu,read,self.order,halt=halt)
        self.assertEqual(reads,list(VISIBLE)+[j for j,_ in path])
        self.assertEqual(len(set(reads)),len(reads))
        return path

    def test_equal_exposure(self):
        for name in POLICIES:
            self.assertEqual(len(self.run_policy(name,self.bank)),10)

    def test_hidden_invariance(self):
        path = self.run_policy("adaptive",self.bank)
        for k in range(10):
            changed = self.bank.copy()
            visible = list(VISIBLE)+[j for j,_ in path[:k]]
            changed[:,np.setdiff1d(np.arange(120),visible)] += 500
            other = self.run_policy("adaptive",changed)
            self.assertEqual(other[:k],path[:k])
            self.assertEqual(other[k][0],path[k][0])

    def test_no_lookahead_stop(self):
        models = {"0":dict(scale=[1,1],weights=[0,0,0]),
                  "1":dict(scale=[1,1,1],weights=[5,0,0,0])}
        path = self.run_policy("adaptive",self.bank,online_stop(models,1))
        self.assertEqual(len(path),1)
        models["0"]["weights"][0] = -5
        self.assertEqual(self.run_policy("adaptive",self.bank,online_stop(models,1)),[])

    def test_first_crossing(self):
        p = np.array([[.5,.9,.95,.3,.5,.5],[.6]*6,[.05,.4,.4,.4,.4,.4]])
        q,b = stop(p)
        np.testing.assert_array_equal(b,[2,10,0])
        np.testing.assert_allclose(q,[.95,.6,.05])
