import unittest
import numpy as np
from src.sam3_negative import designs, SETS, CUTS, SHOTS, REGIONS
from src.sam3_negative_score import choose, metric


class PromptRobustnessTests(unittest.TestCase):
    def test_pairing(self):
        pairs = list(designs())
        self.assertEqual(len(pairs),18)
        self.assertEqual(len({s[0] for s in SETS}),3)
        for (_,a,p),(_,b,q) in zip(pairs[::2],pairs[1::2]):
            self.assertEqual(a,b[:-2])
            self.assertEqual(q,p+[0,0])
            self.assertEqual(b[-2:],[10,11])
            self.assertEqual(len(set(b)),len(b))

    def test_spatial(self):
        self.assertGreaterEqual(REGIONS["query"][0]-REGIONS["tune"][2],192)

    def test_shared_cut(self):
        rows = [dict(shots=k,negative=m,cut=c,f1=float(c==.3 and i>0))
                for k in SHOTS for m in (0,1) for c in CUTS for i in range(3)]
        self.assertEqual(set(choose(rows).values()),{.3})
        for r in rows:
            r["f1"]=0.
        self.assertEqual(set(choose(rows).values()),{.5})

    def test_duplicate_and_strict_threshold(self):
        neg = {i:np.ones((3,3),bool) for i in (4,6)}
        v = metric(np.array([[1.,.7,.3]]),np.array([.5,.7,.8]),[(1,1)]*3,neg,.5)
        self.assertEqual((v["tp"],v["fp"],v["via"]),(1,1,1))
        self.assertAlmostEqual(v["iou_sum"],.7)
