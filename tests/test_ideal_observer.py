import unittest
import numpy as np
from scipy.stats import poisson
from src.ideal_observer import llr, bound, simulate
from src.template_control import closest


class IdealTests(unittest.TestCase):
    def test_poisson_likelihood(self):
        mu=np.array([[4.,10.,8.],[5.,8.,7.]])
        counts=np.array([[0,6,8],[5,3,6]])
        ref=(poisson.logpmf(counts,mu[1])-poisson.logpmf(counts,mu[0])).sum(1)
        np.testing.assert_allclose(llr(counts,mu),ref)
        np.testing.assert_allclose(llr(counts,mu[::-1]),-ref)

    def test_ambiguous(self):
        mu=np.ones((2,9))
        self.assertEqual(bound(mu),.5)
        self.assertEqual(simulate(mu,0,15,2000),[.5,.5])

    def test_bound(self):
        mu=np.array([[3.],[6.]])
        k=np.arange(100)
        a,b=poisson.pmf(k,mu)
        self.assertAlmostEqual(bound(mu),.5*np.sqrt(a*b).sum())
        self.assertLessEqual(.5*np.minimum(a,b).sum(),bound(mu))

    def test_template(self):
        mu=np.array([[1.,3.],[2.,5.]])
        self.assertGreater(closest(mu[1],mu),0)
        self.assertLess(closest(mu[0],mu),0)
        self.assertEqual(closest(mu.mean(0),mu),0)
