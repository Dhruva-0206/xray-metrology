import unittest

import numpy as np

from src.depth import BLOCKS, diagnostics, distance, sites


def point(x,y):
    return x,y,{4096*y+x}


class DepthTests(unittest.TestCase):
    def test_surface_distance(self):
        a,b = point(12,15),point(15,19)
        self.assertEqual(distance(a,b),5)
        self.assertEqual(distance(a,a),0)

    def test_unique_sites_and_cutoff(self):
        a = [point(x,10) for x in (10,13,25,40)]
        b = [point(x,10) for x in (11,30,46)]
        self.assertEqual(sites(a,b),{0:0,2:1})
        self.assertEqual(sites([],b),{})

    def test_feature_partition(self):
        x = np.arange(6)
        self.assertEqual(list(x[BLOCKS["intensity"]]),list(range(5)))
        self.assertEqual(list(x[BLOCKS["votes"]]),[5])
        self.assertEqual(list(x[BLOCKS["full"]]),list(x))

    def test_diagnostics_uses_identity(self):
        a,b = point(10,10),point(30,10)
        _,edges = diagnostics(1,[a,b],[b,a],[b,a])
        self.assertEqual(edges[0,1]["refined"],0)
        with self.assertRaises(ValueError):
            diagnostics(1,[a,b],[b,a],[a,b])
