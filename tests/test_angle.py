import unittest
import numpy as np

from src import angle_bank, varied_bank
from src.angle_bank import ANGLES, ARMS, SETS, angles


class AngleTests(unittest.TestCase):
    def test_arm_sizes(self):
        self.assertEqual([len(angles(a,37.)) for a in ARMS],[15,20,20,20])

    def test_targeted_near_axis(self):
        extra = angles("targeted20",178.)[15:]
        gap = abs((extra-178.+90)%180-90)
        self.assertTrue(np.all(gap<=12+1e-9))

    def test_repeat_uses_existing_view(self):
        extra = angles("repeat20",50.)[15:]
        self.assertTrue(np.all(extra==48.))
        self.assertIn(extra[0],ANGLES)

    def test_keys_disjoint(self):
        ours = {k+angle_bank.RETRY*a for first,n,_ in SETS.values() for k in range(first,first+n) for a in range(6)}
        old = {k+varied_bank.RETRY*a for first,n,*_ in varied_bank.SETS.values()
               for k in range(first,first+n) for a in range(6)}
        self.assertTrue(ours.isdisjoint(old))
