import unittest
import numpy as np
from src.separability import auc, transitions
from src.fics_profiles import edges


class SeparationTests(unittest.TestCase):
    def test_tie(self):
        y = np.array([False, False, True, True])
        self.assertEqual(auc(y, [0, 1, 1, 2]), .875)
        self.assertEqual(auc(y, [2, 1, 1, 0]), .125)

    def test_transitions(self):
        b = np.array([True, False, True, False])
        a = np.array([False, True, True, False])
        for c in (True, False):
            self.assertEqual(list(transitions(b, a, c).values()), [1]*4)

    def test_edge_interpolation(self):
        self.assertEqual(edges(np.array([6000,6000,0,0,0,6000,6000])), (1.5,4.5))

    def test_missing_contrast(self):
        self.assertIsNone(edges(np.array([1000,1000,0,0,0,1000,1000])))

    def test_extra_crossings(self):
        self.assertIsNone(edges(np.array([6000,0,6000,0,0,0,6000,6000,6000])))
