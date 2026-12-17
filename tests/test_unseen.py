import unittest

import numpy as np

from src.neck_bank import SETS
from src.bridge_v2 import geometry
from src.unseen_bank import GROUPS, N, NAMES, SHAPES, scene, variants
from src.unseen_score import metrics


class UnseenTests(unittest.TestCase):
    def test_fresh_design(self):
        ids = [k for first in GROUPS.values() for k in range(first,first+N)]
        self.assertEqual(len(set(ids)),2*N)
        self.assertGreaterEqual(min(ids),max(a+n for a,n in SETS.values()))
        self.assertEqual(N%30,0)

    def test_material_and_topology_checks(self):
        for group,first in GROUPS.items():
            for n in (0,9,15,24,29):
                g = scene(group,n)
                images,lost,sign,phase = variants(g,first+n)
                self.assertEqual(len(images),len(NAMES))
                self.assertTrue(all(x>0 for x in lost))
                mass = images.sum((1,2),dtype=float)
                np.testing.assert_array_equal(mass[5:],np.full(10,mass[1]))
                self.assertTrue((images[5:]!=images[1]).any((1,2)).all())

    def test_geometry_domain(self):
        g = geometry("nominal",0,105000)
        with self.assertRaises(ValueError):
            variants(g,GROUPS["nominal"])

    def test_primary_excludes_control(self):
        x = np.zeros((1,1,2,len(NAMES)))
        x[...,1] = 1.
        x[...,5:7] = 1.
        x[...,7] = 1.
        m = metrics(x,.5)
        self.assertEqual(len(SHAPES),5)
        np.testing.assert_array_equal(m["center"],np.ones((1,1,2)))
        self.assertEqual(m["unseen"].mean(),1/8)
        self.assertEqual(m["unseen_win"].mean(),7.5/8)
        self.assertEqual(m["sensitivity"].mean(),.5)
        self.assertEqual(m["unseen_local"].mean(),.25)
        self.assertEqual(m["unseen_flank"].mean(),0)
