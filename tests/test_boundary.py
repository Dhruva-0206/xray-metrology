import unittest
import numpy as np
from src.boundary import facing_band


class BoundaryTests(unittest.TestCase):
    def test_facing_only(self):
        masks = np.zeros((2,128,128), bool)
        masks[0,50:80,20:61] = True
        masks[1,50:80,66:100] = True
        expected = np.zeros_like(masks[0])
        expected[54:75,59:62] = True
        expected[54:75,65:68] = True
        np.testing.assert_array_equal(facing_band(masks), expected)
        masks[0,60] = False
        self.assertFalse(facing_band(masks)[60].any())

    def test_empty(self):
        with self.assertRaises(ValueError):
            facing_band(np.zeros((2,128,128), bool))

