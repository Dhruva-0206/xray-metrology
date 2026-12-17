import unittest
import numpy as np

from src.threshold_bank import STAGES, keys
from src.threshold_score import fit, interval, MISS


def brute(s,y):
    best = None
    for c in sorted(set(s.tolist())|{np.inf},reverse=True):
        call = s>=c
        loss = MISS*(y&~call).sum()+(~y&call).sum()
        if best is None or loss<best[0]:
            best = (loss,c)
    return best[1]


class ThresholdTests(unittest.TestCase):
    def test_keys_fresh_and_balanced(self):
        k = keys()
        self.assertEqual(len(k),len(set(k)))
        self.assertGreaterEqual(min(k),120000)
        for stage in STAGES.values():
            for _,n in stage.values():
                self.assertEqual(n%40,0)

    def test_fit_matches_brute_force(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            s = np.round(rng.normal(size=30),1)
            y = rng.random(30)<.5
            self.assertEqual(fit(s,y),brute(s,y))

    def test_fit_extremes(self):
        s = np.array([1.,2.,3.])
        self.assertEqual(fit(s,np.zeros(3,bool)),np.inf)
        self.assertEqual(fit(s,np.ones(3,bool)),1.)

    def test_interval_constant(self):
        d = np.full((2,40),.3)
        mean,lo,hi = interval(d,np.random.default_rng(1))
        self.assertAlmostEqual(mean,.3)
        self.assertAlmostEqual(lo,.3)
        self.assertAlmostEqual(hi,.3)
