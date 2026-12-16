import unittest
import numpy as np
from src.threshold_sweep import classify, choose, collect, counts, losses


class ThresholdTests(unittest.TestCase):
    def test_tie(self):
        p=np.ones((2,7),int)
        y=np.array([0,1])
        self.assertEqual(choose(p,y),3)
        p[0,[2,4]]=0
        self.assertEqual(choose(p,y),2)

    def test_review(self):
        image=np.array([[.5,.45,.6]])
        seeds=np.array([[0,0],[0,2]])
        self.assertEqual(classify(image,seeds,4),[1,1,1,0,-1,-1,-1])
        self.assertEqual(counts(np.array([-1,0,1]),np.array([1,1,0])),
                         dict(miss=1,alarm=1,review=1,wrong_or_review=3))

    def test_paired_loss(self):
        y=np.array([1,1,0])
        b=np.ones((3,2))
        p=np.array([[0,1],[-1,0],[0,0]])
        np.testing.assert_array_equal(losses(p,b,y),[[1,0],[0,1],[0,0]])

    def test_reserved(self):
        for split in ("test","calibration","shift"):
            with self.assertRaises(ValueError):
                collect(split)
