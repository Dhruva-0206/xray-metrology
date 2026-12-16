import unittest
import numpy as np
from scipy.stats import rankdata
from src.prevalence import midrank, take, queues, scores
from src.cost_audit import features


class PrevalenceTests(unittest.TestCase):
    def test_tied_ranks_against_expansion(self):
        v = np.array([3, 1, 1, 2])
        w = np.array([1, 3, 2, 4])
        expected = rankdata(np.repeat(v, w))
        np.testing.assert_array_equal(np.repeat(midrank(v, w), w), 2*expected-1)

    def test_partial_boundary(self):
        w = np.array([1, 999, 1])
        got = take(w, np.ones(3), np.array([0, 2, 1]), 100)
        np.testing.assert_array_equal(got, [1, 98, 1])
        with self.assertRaises(ValueError):
            take(w, w, w, 1002)

    def test_rank_scale(self):
        x = np.random.default_rng(1).normal(size=(160, 4))
        np.testing.assert_allclose(scores(x, np.full(160, 500))[2], features(x))

    def test_priority_and_spill(self):
        w = np.array([2, 1, 9])
        d = queues(w, np.array([True, True, False]), w, w, np.arange(3), 8)
        self.assertTrue((d.sum(1) == 8).all())
        np.testing.assert_array_equal(d[-2], [2, 1, 5])
        np.testing.assert_array_equal(d[-1], [0, 0, 8])
