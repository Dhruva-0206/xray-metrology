import unittest
import numpy as np

from src import connect_bank
from src.pilot import radon
from src.material_bank import ANGLES
from src.varied_bank import CUTS, HELD, NAMES, POS, RETRY, SETS, T, TRAIN, window


class VariedTests(unittest.TestCase):
    def test_layout(self):
        self.assertEqual([NAMES[i] for i in np.flatnonzero(POS)],["bridge","shaved"])
        self.assertTrue(set(HELD).isdisjoint(TRAIN))
        self.assertEqual([NAMES[i].split("_")[0] for i in HELD],["stepped"]*2+["beaded"]*2)
        self.assertNotIn(1,CUTS)

    def test_keys_disjoint(self):
        ours = {k+RETRY*a for first,n,*_ in SETS.values() for k in range(first,first+n) for a in range(6)}
        old = {k+connect_bank.RETRY*a for first,n,*_ in connect_bank.SETS.values()
               for k in range(first,first+n) for a in range(6)}
        self.assertTrue(ours.isdisjoint(old))

    def test_window_centres_midpoint(self):
        im = np.zeros((128,128))
        im[50,70] = 1
        w,rel = window(radon(im,ANGLES),[[50,60],[50,80]])
        self.assertTrue(np.all(abs(T[w.argmax(1)])<=1))
        self.assertTrue(np.all(np.diff(rel)>0))


class FinalTests(unittest.TestCase):
    def test_conditions_have_sets(self):
        from src.varied_bank import CONDITION, CONDITIONS
        for c in CONDITIONS:
            self.assertIn("cal_"+c,SETS)
            self.assertIn("test_"+c,SETS)
            self.assertIn(c,CONDITION)
        self.assertEqual(SETS["test_shift"][2],"shift")

    def test_interval_constant(self):
        from src.final_score import interval
        mean,lo,hi = interval([np.full(10,.2),np.full(7,-.1)],np.random.default_rng(0))
        self.assertAlmostEqual(mean,.05)
        self.assertAlmostEqual(lo,.05)
        self.assertAlmostEqual(hi,.05)
