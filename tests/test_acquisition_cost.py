import unittest

import numpy as np

from src.acquisition_cost import components, loss, select, policies
from src.integrated import ARMS, BUDGETS


class AcquisitionCostTests(unittest.TestCase):
    def test_class_weighted_views_and_errors(self):
        y = np.array([[True,False,True,False]])
        c = components(y,np.array([[False,True,True,False]]),np.array([[25,15,25,15]]))
        np.testing.assert_allclose(c,[[.5,.5,10,0]])
        self.assertAlmostEqual(loss(c,.1,5,.01)[0],.71)
        self.assertAlmostEqual(loss(c,0,5,1)[0],.5)

    def test_equal_cost_prefers_shorter(self):
        data = np.zeros((2,2,4,4))
        data[0,:,:,2:] = 10
        self.assertEqual(select(["long","short"],data,(.5,5,0))[0],1)

    def test_extra_views_must_earn_cost(self):
        data = np.zeros((2,2,4,4))
        data[0,:,:,0] = .1
        data[1,:,:,2:] = 10
        self.assertEqual(select(["short","long"],data,(.5,5,.01))[0],1)
        self.assertEqual(select(["short","long"],data,(.5,5,.03))[0],0)

    def test_policy_set(self):
        z = np.zeros((2,4,len(ARMS),len(BUDGETS)))
        record = dict(thresholds=[.5]*6,temperatures=[1.]*6)
        arms = list(policies(z,record))
        self.assertEqual(len(set(r[0] for r in arms)),33)
        self.assertEqual(sum(np.all(r[2]==15) for r in arms),1)
        self.assertTrue(all(np.all(v==25) for name,_,v in arms if "stop" in name))
