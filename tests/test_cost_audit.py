import unittest
import numpy as np
from src.cost_audit import review, folds, calibrate


class CostTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[.4, 1], [.6, 1], [.7, 1]])
        self.p = np.array([.2, .6, .1])
        self.tie = np.arange(3)

    def test_cost_switch(self):
        for ratio, expected in [(2, 1), (5, 0)]:
            mask = review(self.x, self.p, ratio, 1, self.tie)
            self.assertEqual(mask.sum(), 1)
            self.assertTrue(mask[expected])

    def test_mandatory(self):
        self.x[2, 1] = .4
        self.assertTrue(review(self.x, self.p, 20, 1, self.tie)[2])
        with self.assertRaises(ValueError):
            review(self.x, self.p, 20, 0, self.tie)

    def test_groups(self):
        ids = np.repeat(np.arange(40), 16)
        batches = list(folds(ids))
        np.testing.assert_array_equal(np.sum(batches, axis=0), np.ones(640))
        for batch in batches:
            self.assertEqual(len(np.unique(ids[batch])), 10)
            self.assertFalse(set(ids[batch]) & set(ids[~batch]))

    def test_intercept(self):
        a = np.ones((4, 1))
        p = calibrate(a, np.array([0, 0, 0, 1]), a)
        np.testing.assert_allclose(p, .25, atol=1e-5)

    def test_ties(self):
        mask = review(self.x, np.zeros(3), 2, 1, self.tie[::-1])
        self.assertTrue(mask[2])
