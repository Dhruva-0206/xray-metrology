import unittest
import numpy as np
from src.detectability import call, totals


class DetectabilityTests(unittest.TestCase):
    def test_missing_and_diagonal(self):
        centers=np.array([[0,0],[2,2]])
        self.assertEqual(call(np.eye(3),centers,4),0)
        self.assertEqual(call(np.eye(3),centers,8),1)
        self.assertEqual(call(np.zeros((3,3)),centers,4),-1)

    def test_transitions(self):
        r=totals([dict(truth=t,clean=t,fbp=b,pred=p) for t,b,p in
                  [(1,1,0),(1,0,1),(0,0,1),(0,1,0),(1,1,-1)]])
        for key in ("miss","alarm","review","lost","invented","recovered","cleared"):
            self.assertEqual(r[key],1)
        self.assertEqual(r["visible_fbp"],2)
