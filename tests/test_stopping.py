import unittest

import numpy as np
from scipy.special import expit

from src.stopping_score import (GROUPS, first_crossing, measure, online_halt,
                                reliability, temperature)


class StoppingTests(unittest.TestCase):
    def test_disjoint_scenes(self):
        keys = [k for start,n in GROUPS.values() for k in range(start,start+n)]
        self.assertEqual(len(set(keys)),len(keys))
        self.assertGreaterEqual(min(keys),30320)

    def test_scale_preserves_classes(self):
        z = np.array([-6.,-4.,4.,6.])
        t = temperature(z,np.array([0,1,0,1]))
        self.assertGreater(t,1)
        np.testing.assert_array_equal(expit(z/t)>=.5,z>=0)

    def test_stop_both_sides_and_cap(self):
        p = np.array([[.02,.8,.3,.5,.5,.5],[.5,.97,.3,.1,.7,.4],[.6]*6])
        q,v = first_crossing(p,.95)
        np.testing.assert_array_equal(v,[15,16,25])
        np.testing.assert_allclose(q,[.02,.97,.6])

    def test_callback(self):
        m = {"0":dict(weights=[4.,0,0],scale=[1,1])}
        self.assertTrue(online_halt(m,[1]*6,0)(0,[]))
        self.assertFalse(online_halt(m,[2]*6,0)(0,[]))

    def test_count_new_and_repaired_misses(self):
        y = np.array([[True,True,False,False]])
        p = np.array([[.01,.99,.99,.01]])
        row = measure(p,y,np.full_like(p,15),1-p)
        self.assertEqual((row["new_miss"],row["fixed_miss"],row["early_errors"]),(1,1,2))
        self.assertEqual(reliability(y.astype(float),y),0.)
