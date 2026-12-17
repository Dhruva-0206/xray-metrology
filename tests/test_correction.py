import unittest

import numpy as np

from src.correction import STRIP, REGIONS, attach, defer, descriptor, metrics, predictions


def point(x):
    return x,10,{40960+x}


class CorrectionTests(unittest.TestCase):
    def test_strip(self):
        self.assertLessEqual(REGIONS["tune"][2],STRIP[0])
        self.assertLessEqual(STRIP[2],REGIONS["query"][0])
        self.assertEqual((STRIP[2]-STRIP[0])%128,0)

    def test_symmetry(self):
        X = np.arange(12).reshape(2,6)
        bank = [point(1),point(2)]
        self.assertEqual(descriptor(X,bank,0,1,2),descriptor(X,bank,1,0,2))

    def test_review_budget(self):
        rows = [{"risk":i} for i in range(14)]
        self.assertEqual(defer(rows,"risk"),{12,13})

    def test_spurious_edge(self):
        rows = [dict(a=0,b=1,risk=0,disagreement=0)]
        self.assertEqual(attach([],[],rows),0)
        self.assertNotIn("truth",rows[0])
        self.assertIsNone(next(metrics(rows,0))["mae"])

    def test_recover_constant_bias(self):
        train = [dict(x=[1],image=i,disk=6,refined=5,truth=4) for i in (14,24,18)]
        rows = [dict(x=[1],disk=9,refined=8)]
        predictions(train,rows)
        self.assertAlmostEqual(rows[0]["corrected"],7)
        self.assertEqual(rows[0]["selected"],8)
        self.assertAlmostEqual(rows[0]["spread"],0)
