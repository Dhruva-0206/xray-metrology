import unittest
from src.pilot import gap, phantom


class GapTests(unittest.TestCase):
    def test_widths(self):
        for width in range(2, 11):
            self.assertEqual(gap(phantom(width).any(0)), (width, "ok"))

    def test_missing(self):
        self.assertEqual(gap(phantom(4)[0]), (None, "missing"))

    def test_bridge(self):
        mask = phantom(4).any(0)
        mask[64, 42:87] = True
        self.assertEqual(gap(mask), (None, "merged"))

