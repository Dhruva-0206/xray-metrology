import unittest
import numpy as np
from src.connection_scores import strength
from src.robustness import boundary, evaluate, boot


class RobustnessTests(unittest.TestCase):
    def test_widest_path(self):
        a=np.array([[.9,.2,.8],[.6,.6,.6]])
        self.assertEqual(strength(a,[[0,0],[0,2]]),(.6,.8))
        a[0,0]=.1
        self.assertEqual(strength(a,[[0,0],[0,2]]),(.1,.1))

    def test_ties(self):
        t,q=boundary(np.array([1.,1.,0.,0.]),.25)
        self.assertEqual((t,q),(1.,.5))
        d=np.zeros((6,7))
        d[:,6]=2
        d[:,5]=[1,1,0,0,1,2]
        d[-2:,4]=1
        r=evaluate(d,t,q)
        self.assertEqual(r["alarms"],1)
        self.assertEqual(r["forced_misses"],.5)

    def test_missing_seed(self):
        d=np.array([[0,0,0,0,1,.1,.2]])
        r=evaluate(d,.5,1.)
        self.assertEqual((r["missing_seed"],r["forced_misses"],r["auto_misses"]),(1,1,0))

    def test_resampled_threshold(self):
        d=np.ones((5,2,40,8))
        scene=np.tile(np.arange(40),(3,1))
        seeds=np.tile(np.arange(5),(3,1))
        np.testing.assert_allclose(boot(d,scene,seeds,.25),75)
        d[:,1]=2
        np.testing.assert_allclose(boot(d,scene,seeds,.25),0)
        d[:,1]=0
        np.testing.assert_allclose(boot(d,scene,seeds,.25),100)

    def test_seed_order(self):
        d=np.ones((5,2,40,8))
        d[0,1]=2
        np.testing.assert_allclose(boot(d,np.zeros((2,40),int),
                                       np.array([[0]*5,[1]*5]),.25),[0,75])
