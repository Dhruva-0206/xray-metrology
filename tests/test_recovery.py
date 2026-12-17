import unittest

import numpy as np

from src.recovery import compact, folds, merge, report


class RecoveryTests(unittest.TestCase):
    def test_support_and_replacement(self):
        y,x = np.indices((100,100))
        peaks = [(30,30),(52,30),(30,52),(52,52)]
        im = sum(80*np.exp(-((x-u)**2+(y-v)**2)/24) for u,v in peaks)
        hints = [(u,v,set()) for u,v in peaks]
        self.assertFalse(compact(im,[hints[:1]]))
        group = compact(im,[hints[:2]])
        self.assertEqual(len(group),4)
        self.assertEqual(len(merge(hints+[(80,80,set())],group)),5)

    def test_guard_and_grouping(self):
        rows = [dict(lo=x,hi=x+14,image=k) for x in (10,117,125,300,470) for k in (14,33)]
        seen = []
        for left,tr,te in folds(rows):
            seen.extend(te)
            for r in tr:
                self.assertTrue(r["hi"]<left-40 or r["lo"]>=left+168)
            self.assertEqual(sum(r["image"]==14 for r in te),len(te)//2)
        self.assertCountEqual(seen,rows)

    def test_equal_budgets(self):
        rows = [dict(corrected=i,truth=0,risk=i,residual_risk=i,disagreement=i)
                for i in range(10)]
        stats = [r for r in report("test",rows) if r["budget"]==.2]
        self.assertEqual(len(stats),4)
        self.assertTrue(all(r["retained_matches"]==8 for r in stats))
        self.assertAlmostEqual(stats[-1]["mae"],3.5)
