import unittest

import numpy as np

from src.final_v3_bank import GROUP, N as OLD_N
from src.material_bank import GROUPS, N, geometry, controls, change
from src.material_score import estimate, wins
from src.material_oracle import bound


class MaterialTests(unittest.TestCase):
    def test_fresh_blocks(self):
        keys = [k for first in GROUPS.values() for k in range(first,first+N)]
        self.assertEqual(len(set(keys)),2*N)
        self.assertGreaterEqual(min(keys),max(GROUP.values())+OLD_N)
        self.assertEqual(N%40,0)

    def test_interventions(self):
        for group,first in GROUPS.items():
            for n in (0,9,20,34,39):
                g = geometry(group,n,first+n)
                images,mass,extra,lost = controls(g)
                self.assertTrue(0<lost<=extra)
                self.assertEqual(mass[0],mass[4])
                self.assertEqual(mass[1],mass[2])
                self.assertEqual(mass[1],mass[3])
                self.assertEqual(mass[1]-mass[0],extra)
                # Subpixel removals and additions can cancel in the same pooled pixel.
                self.assertLessEqual(abs(images[1]-images[2]).sum(),2*lost)
                self.assertTrue(np.all(images[4]<=images[1]))

    def test_empty_capacity(self):
        zeros = np.zeros((2,2),bool)
        with self.assertRaises(ValueError):
            change(zeros,zeros,zeros,1,True)

    def test_stratified_bootstrap_and_ties(self):
        x = np.array([[[1.,0.],[1.,0.]],[[0.,0.],[0.,0.]]])
        weights = np.array([[[2,0],[0,2]],[[1,1],[2,0]]])
        self.assertEqual(estimate(x,weights),dict(mean=.25,lo=.25,hi=.25))
        np.testing.assert_array_equal(wins(x,x),np.full_like(x,.5))

    def test_poisson_bound(self):
        x,y = np.array([0.]),np.array([4.])
        self.assertEqual(bound(x,x),.5)
        self.assertAlmostEqual(bound(x,y),.5*np.exp(-2))
        self.assertEqual(bound(x,y),bound(y,x))
