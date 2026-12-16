import unittest
import numpy as np
from src.bridge_v2 import geometry, connected, layout, SPLITS


class BridgeTests(unittest.TestCase):
    def test_partition(self):
        jobs=list(layout())
        self.assertEqual(len(set(k for _,_,k in jobs)),sum(SPLITS.values()))
        self.assertEqual(jobs,list(layout()))

    def test_adjacency(self):
        centers=np.array([[0,0],[2,2]])
        self.assertFalse(connected(np.eye(3),centers))
        self.assertTrue(connected(np.eye(3),centers,True))

    def test_matched_twins(self):
        for job in list(layout())[:10]:
            g=geometry(*job)
            open_image,bridge=g["clean"][g["bridge"].argsort()]
            self.assertTrue((bridge>=open_image).all())
            self.assertGreater(bridge.sum(),open_image.sum())
            self.assertTrue(.35<=g["gap_px"]<6.5)
            self.assertEqual(g["clean"].dtype,np.float32)

    def test_repeatable(self):
        job=next(layout())
        a,b=geometry(*job),geometry(*job)
        for field in a:
            np.testing.assert_array_equal(a[field],b[field])
