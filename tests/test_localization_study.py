import unittest
import numpy as np
from src.localization_study import adjusted, diagnostic, outside, variants
from src.fit_surfaces import templates,render_templates
from src.bridge_v2 import geometry


class LocalizationStudyTests(unittest.TestCase):
    def test_batched_review(self):
        from src.localization_review import reviews
        rng = np.random.default_rng(33)
        p = rng.random((2,3,320))
        y = rng.random((3,320))>.5
        tie = rng.random((3,320))
        a = reviews(p,y,tie)
        for i in range(2):
            for j in range(3):
                np.testing.assert_array_equal(a[i,j],reviews(p[i,j],y[j],tie[j]))

    def test_coordinates(self):
        p = np.array([64.,65.,.6,.8,0.,1.])
        np.testing.assert_allclose(adjusted(p,axial=1)[:2],[64.6,65.8])
        np.testing.assert_allclose(adjusted(p,transverse=1)[:2],[64.8,64.4])
        self.assertEqual(adjusted(p,gap=-1)[5],.25)
        self.assertEqual(p[5],1.)

    def test_replay(self):
        g = geometry("development",80,10080)
        image = g["clean"][0]
        lib,p = templates(image)
        np.testing.assert_array_equal(lib,render_templates(image,p)[0])
        np.testing.assert_array_equal(g["clean"][0,outside()],g["clean"][1,outside()])
        for _,pars,_,_ in variants(p,.35):
            a,_ = render_templates(image,pars)
            np.testing.assert_array_equal(a[:,outside()],lib[:,outside()])

    def test_privileged_separation(self):
        p = np.ones(10)
        g = dict(origin_xy=[63.,64.],angle_deg=0.,gap_px=3.)
        d = list(diagnostic(p,g))
        self.assertEqual(d[0][1][5],1.)
        self.assertEqual(d[1][1][5],3.)
        self.assertTrue(set(v[0] for v in variants(p,.95)).isdisjoint(v[0] for v in d))
