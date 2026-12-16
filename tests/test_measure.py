import unittest
import numpy as np
from scipy.special import ndtr
from src.measure import measure
from src.pilot import phantom


class TestMeasure(unittest.TestCase):
    def test_empty_and_merged(self):
        self.assertEqual(measure(np.zeros((128,128)))[1],"missing")
        self.assertEqual(measure(np.ones((128,128)))[1],"merged")

    def test_invalid(self):
        with self.assertRaises(ValueError):
            measure(np.full((128,128), np.nan))

    def test_pixel_coverage(self):
        x = np.arange(128)
        for phase in np.arange(0,1,.125):
            a,b = 60+phase, 65.75+phase
            p = np.clip(a+.5-x,0,1)+np.clip(x-b+.5,0,1)
            result,status = measure(np.tile(p,(128,1)))
            self.assertEqual(status,"ok")
            self.assertAlmostEqual(result["gradient"][0],5.75)
            self.assertLess(abs(result["linear"][0]-5.75),.18)

    def test_profile(self):
        x=np.arange(128)
        p=ndtr((60.32-x)/.45)+ndtr((x-66.14)/.45)
        result,_=measure(np.tile(p,(128,1)))
        self.assertAlmostEqual(result["profile"][0],5.82)

    def test_integer(self):
        for width in range(2,11):
            self.assertEqual(measure(phantom(width).any(0))[0]["integer"][0],width)
