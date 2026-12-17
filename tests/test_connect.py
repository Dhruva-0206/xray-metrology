import unittest
import numpy as np

from src.connect_bank import SETS, RETRY, patch
from src.connect_score import UNSEEN, CENTRE, CONNECTED, d_names, threshold
from src.unseen_bank import NAMES


class ConnectTests(unittest.TestCase):
    def test_variant_indices(self):
        self.assertEqual(list(NAMES[UNSEEN]),d_names())
        self.assertEqual(NAMES[CENTRE],"trained_cut")
        self.assertEqual([NAMES[i] for i in CONNECTED],["bridge","shaved"])

    def test_keys_disjoint(self):
        keys = [k+RETRY*a for name,(first,n,*_) in SETS.items() for k in range(first,first+n)
                for a in range(1 if name.startswith("pilot") else 6)]
        self.assertEqual(len(keys),len(set(keys)))
        self.assertGreaterEqual(min(keys),130000)

    def test_threshold_retains_target(self):
        rng = np.random.default_rng(0)
        for n in (5,10,37,400):
            q = rng.normal(size=n)
            self.assertGreaterEqual((q>=threshold(q)).mean(),.8)

    def test_patch_axis(self):
        im = np.zeros((128,128))
        im[64,40:90] = 1     # horizontal line through both centres
        p = patch(im,[[64,50],[64,80]])
        self.assertEqual(int(np.argmax(p.sum(1))),len(p)//2)
