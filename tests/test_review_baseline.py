import unittest
import numpy as np
from src.review_baseline import decisions, evaluate, interval


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.d=np.zeros((6,7))
        self.d[:,4]=[0,1,0,1,0,1]
        self.d[:,5]=[.01,.49,.51,.99,.4,.6]
        self.d[:,6]=1

    def test_margin_and_expected_random(self):
        r=evaluate(self.d,2)
        self.assertEqual(r["risk"],0)
        self.assertAlmostEqual(r["random_risk"],2/6)
        self.assertAlmostEqual(r["random_miss"],2/3)
        self.assertEqual(r["correct_releases"],2)

    def test_mandatory(self):
        self.d[0,6]=.1
        self.assertTrue(decisions(self.d,1)[0])
        self.assertAlmostEqual(evaluate(self.d,2)["random_risk"],.4)
        with self.assertRaises(ValueError):
            decisions(self.d,0)

    def test_blind_to_labels(self):
        self.d[:,5]=.5
        first=decisions(self.d,2)
        self.d[:,4]=1-self.d[:,4]
        self.assertEqual(first.sum(),2)
        np.testing.assert_array_equal(first,decisions(self.d,2))

    def test_perfect_cluster_interval(self):
        a=np.zeros((640,7))
        a[:,0]=np.repeat(np.arange(40),16)
        a[:,6]=1
        np.testing.assert_allclose(interval(a),0)
