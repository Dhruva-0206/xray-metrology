import unittest

import numpy as np

from src.fit_surfaces import render_templates
from src.material_bank import GROUPS, N
from src.neck_bank import SETS, interrupted, path_strength
from src.neck_score import threshold, training


class NeckTests(unittest.TestCase):
    def test_no_reuse(self):
        ids = [k for first,n in SETS.values() for k in range(first,first+n)]
        self.assertEqual(len(ids),len(set(ids)))
        self.assertGreaterEqual(min(ids),max(GROUPS.values())+N)

    def test_path_bends_but_does_not_cross_diagonals(self):
        a = np.array([[1,1,0,0],[0,.4,1,1]])
        self.assertEqual(path_strength(a),.4)
        a[1,1] = 0
        self.assertEqual(path_strength(a),0)

    def test_balancing(self):
        x = np.zeros((3,2,5,47))
        x[:,:,2] = 9
        for hard in (False,True):
            X,y,w = training(x,26,hard)
            self.assertEqual(X.shape,(30 if hard else 24,26))
            self.assertAlmostEqual(w[y].sum(),w[~y].sum())
            self.assertEqual((X[:,0]==9).sum(),6 if hard else 0)
            self.assertFalse(y[X[:,0]==9].any())

    def test_cutoff(self):
        self.assertEqual(threshold(np.arange(10)),2)
        self.assertEqual(threshold([0,0,1,1,1]),0)

    def test_template_conservation(self):
        for gap in (.25,2.,6.):
            p = np.array([63.5,63.5,0,1,0,gap,.04,.04])
            lib,_ = render_templates(np.zeros((128,128)),p)
            cut = interrupted(lib,p)
            np.testing.assert_array_equal(cut[::4],lib[::4])
            np.testing.assert_allclose(cut.sum((1,2),dtype=float),
                                       lib.sum((1,2),dtype=float),atol=1e-5)
            self.assertGreater(np.abs(cut-lib).sum(),0)

    def test_crowded_template_fallback(self):
        y,x = np.indices((128,128))
        p = np.array([64,64,0,1,0,1,.04,.04])
        lib = np.zeros((12,128,128),dtype="f")
        lib[:,(abs(x-64)<8)&(abs(y-64)<10)] = 1
        lib[::4,64,64] = 0
        out = interrupted(lib,p)
        self.assertLess(out[1,64,64],1)
        np.testing.assert_allclose(out.sum((1,2),dtype=float),lib.sum((1,2),dtype=float))
