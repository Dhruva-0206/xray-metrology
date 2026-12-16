import unittest
import numpy as np
from src.one_view import means, evidence, AVAILABLE
from src.shape_mix import forward, propose, nll
from src.fit_surfaces import support


class GeometryTests(unittest.TestCase):
    def test_crop_forward(self):
        rng = np.random.default_rng(73)
        lib = np.repeat(rng.random((1,128,128)),12,0)
        lib[:,56:73,58:70] = rng.random((12,17,12))
        mu = forward(lib,.95,2000)
        for i in (0,4,11):
            np.testing.assert_allclose(mu[i],means(lib[i],.95,2000),atol=1e-8)

    def test_likelihood_sign_and_additivity(self):
        rng = np.random.default_rng(74)
        mu = rng.uniform(5,10,(12,8,3))
        obs = rng.poisson(mu[2])
        cost = nll(mu,obs)
        self.assertAlmostEqual(cost[0]-cost[2],evidence(mu[[0,2]],obs))
        np.testing.assert_allclose(cost,nll(mu[:,:,:2],obs[:,:2])+nll(mu[:,:,2],obs[:,2]))
        self.assertAlmostEqual(float(support(np.zeros(12))),0.)

    def test_policy_scope(self):
        y,x = np.indices((128,128))
        a = ((y-64)**2+(abs(x-64)-16)**2<=14**2).astype("f")
        _,_,_,choices = propose(a,.35,2000,np.random.default_rng(7))
        self.assertEqual(choices.pop("repeat"),0)
        self.assertTrue(set(choices.values())<=set(AVAILABLE))
