import unittest
import numpy as np
from src.one_view import VISIBLE, AVAILABLE, evidence, separation, plan, simulate
from src.bridge_v2 import SCALE, THETA, backproject
from src.pcb_localize import WINDOWS, tiles, segments, evaluate


class OneViewTests(unittest.TestCase):
    def test_hidden_invariance(self):
        x,bank,_,_,_,blur = simulate(0)
        modified = bank[0].copy()
        modified[:,AVAILABLE] = 0
        recons = backproject((-np.log(np.maximum(modified[:,VISIBLE],1)/2000)/SCALE).astype("f"),
                             THETA[VISIBLE]).astype("f")
        np.testing.assert_array_equal(x[0],recons)
        def choose(a):
            return plan(a,blur,2000,np.random.default_rng(12))[2]
        choices = choose(x[0])
        self.assertEqual(choices,choose(recons))
        self.assertTrue(set(choices.values())<=set(AVAILABLE))
        self.assertEqual(len(AVAILABLE),105)

    def test_likelihood(self):
        mu = np.array([[10,20],[15,5]])
        self.assertGreater(evidence(mu,mu[1]),0)
        self.assertLess(evidence(mu,mu[0]),0)
        self.assertEqual(evidence(mu[[0,0]],mu[0]),0)
        np.testing.assert_array_equal(separation(mu[:,:,None]),separation(mu[::-1,:,None]))

    def test_disjoint(self):
        self.assertGreaterEqual(WINDOWS["query"][0]-WINDOWS["support"][2],192)
        for l,t,r,b in WINDOWS.values():
            pixels = np.zeros((b-t,r-l),int)
            for x,y in tiles(r-l,b-t):
                pixels[y+32:y+160,x+32:x+160]+=1
            self.assertTrue(np.all(pixels==1))

    def test_empty_and_duplicate(self):
        obj = (60,60,{1,2,3})
        self.assertEqual(len(evaluate([obj],[obj,obj])[0]),1)
        self.assertEqual(evaluate([],[obj])[0],[])
        self.assertEqual(evaluate([obj],[])[0],[])

    def test_tile_boundary(self):
        mask = np.zeros((192,192),bool)
        mask[40,160] = True
        self.assertIsNone(segments(mask,0,0))
        mask = np.roll(mask,-128,axis=1)
        self.assertEqual(segments(mask,128,0)[:2],(160,40))
