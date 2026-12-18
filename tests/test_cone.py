import unittest
import numpy as np

from src import cone_bank as cb


class ConeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = cb.geometry("mid",200000)
        cls.vols = cb.volumes(cls.g,200000)

    def test_equal_material(self):
        sums = self.vols.reshape(len(cb.NAMES),-1).sum(1)
        self.assertTrue(np.allclose(sums,sums[1]))

    def test_variants_differ(self):
        for j in range(len(cb.NAMES)):
            if j!=1:
                self.assertGreater(abs(self.vols[j]-self.vols[1]).sum(),0)

    def test_ramp_has_zero_dc(self):
        self.assertAlmostEqual(cb.ramp().sum(),0,places=2)

    def test_reconstruction_inside_joint(self):
        line = cb.project(self.vols[1:2])
        lam = cb.expected(line,1e9)
        c1,_ = cb.centres(self.g)
        value = cb.fdk(lam[0],1e9,c1[None])[0]
        self.assertGreater(value,.8)
        self.assertLess(value,1.2)

    def test_keys_do_not_overlap_retired_ranges(self):
        for first,size,_ in cb.SETS.values():
            self.assertGreaterEqual(first,200000)


class ConeScoreTest(unittest.TestCase):
    def test_network_shape(self):
        import torch
        from src.cone_score import network
        out = network()(torch.zeros(3,2,9,17,33))
        self.assertEqual(tuple(out.shape),(3,1))

    def test_per_scene_perfect_ranking(self):
        from src.cone_score import per_scene
        s = np.zeros((4,2,len(cb.NAMES)))
        s[...,cb.POS] = 1
        llr = np.zeros((4,2,len(cb.CUTS),2))
        llr[...,0] = 1
        r = per_scene(s,llr,.5)
        self.assertTrue(np.allclose(r["held_2afc"],1))
        self.assertTrue(np.allclose(r["held_gap"],0))
        self.assertTrue(np.allclose(r["sensitivity"],1))
        self.assertTrue(np.allclose(r["held"],0))

    def test_threshold_keeps_target(self):
        from src.cone_score import threshold
        x = np.arange(100.)
        self.assertAlmostEqual((x>=threshold(x)).mean(),.8)


if __name__=="__main__":
    unittest.main()
