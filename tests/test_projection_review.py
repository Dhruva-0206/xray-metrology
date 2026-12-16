import unittest
import numpy as np
from src.local_edits import alternatives, evidence
from src.withheld import retained, reduced
from src.score_review import policy, outcomes
from src.bridge_v2 import connected, VIEWS


class ReviewEvidenceTests(unittest.TestCase):
    def test_holdout_isolation(self):
        for v in VIEWS:
            a=np.full((128,v),1750)
            keep=retained(a)
            self.assertEqual(keep.sum(),2*v//3)
            orig=reduced(a,2000)
            a[:,~keep]=1
            np.testing.assert_array_equal(orig,reduced(a,2000))

    def test_edits(self):
        y,x=np.indices((128,128))
        centers=np.array([[60,49],[67,80]])
        im=sum(((y-i)**2+(x-j)**2<15**2).astype(float) for i,j in centers)
        a=alternatives(im,centers)
        np.testing.assert_array_equal(a[0],im)
        self.assertEqual([connected(p>=.5,centers) for p in a[1:]],[False]*3+[True]*3)

    def test_evidence_sign(self):
        self.assertGreater(evidence(np.array([6,7,8,3,4,9])),0)
        self.assertLess(evidence(np.array([1,7,8,3,4,9])),0)

    def test_quota_and_mandatory(self):
        x=np.ones((10,5))
        x[0,1]=.1
        tie=np.arange(10)
        d=policy(x,2,tie)
        self.assertTrue(d[:,0].all())
        self.assertTrue((d.sum(1)==2).all())
        with self.assertRaises(ValueError):
            policy(x,0,tie)

    def test_fixed_calls(self):
        x=np.ones((4,5))
        x[:2,0]=.1
        y=np.array([1,0,1,0])
        m,a=outcomes(x,y,np.array([[True,False,False,False],[False,False,False,True]]))
        np.testing.assert_array_equal(m,[0,1])
        np.testing.assert_array_equal(a,[1,0])
