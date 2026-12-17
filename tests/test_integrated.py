import unittest

import numpy as np

from src.integrated import BUDGETS, SETS, VISIBLE, acquire, decide
from src.integrated_score import evaluate_paths, outcomes
from src.sensitivity_bank import SETS as OLD


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.record = dict(thresholds=[.45]*6,temperatures=[1.]*6)
        rng = np.random.default_rng(56)
        self.mu = rng.uniform(100,150,(12,128,120))
        self.bank = rng.poisson(self.mu[0])

    def test_split(self):
        used = set()
        for name,(first,n) in SETS.items():
            keys = set(range(first,first+n))
            self.assertFalse(used & keys)
            used.update(keys)
            if name in ("fit","calibration"):
                self.assertEqual(OLD[name],(first,n))
            else:
                self.assertTrue(first>=60000)

    def test_prefix_and_single_read(self):
        def run(bank,b):
            reads = []

            def read(j):
                reads.append(j)
                return bank[:,j]

            rows,path = acquire("adaptive",self.mu,1,[0]*9,2000,.35,read,None,
                                lambda budget,row:budget==b)
            self.assertEqual(path,reads)
            self.assertEqual(path[:15],list(VISIBLE))
            self.assertEqual(len(set(path)),15+b)
            return rows,path

        full,angles = run(self.bank,10)
        for j,b in enumerate(BUDGETS):
            changed = self.bank.copy()
            changed[:,np.setdiff1d(np.arange(120),angles[:15+b])] += 100
            rows,path = run(changed,b)
            self.assertEqual(path,angles[:15+b])
            np.testing.assert_array_equal(rows,full[:j+1])

    def test_threshold_and_confidence_are_distinct(self):
        call,_,halt = decide(-.1,0,self.record,.95)
        self.assertTrue(call)
        self.assertFalse(halt)
        self.assertTrue(decide(-.1,5,self.record,.95)[2])

    def test_first_exit_and_full_reference(self):
        z = np.array([[[-5,5,5,5,5,5],[0,0,4,-4,-4,-4]]])
        call,_,views = evaluate_paths(z,self.record,.95)
        full,_,cap = evaluate_paths(z,self.record,0)
        np.testing.assert_array_equal(views,[[15,17]])
        np.testing.assert_array_equal(cap,[[25,25]])
        np.testing.assert_array_equal(call,~full)
        np.testing.assert_array_equal(outcomes(full,call,views),[[1,1,32]])
