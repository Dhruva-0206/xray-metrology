import unittest
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from src.train_bridge import Counts,band
from src.pilot import radon
from src.score_bridge import compare


class TrainingChecks(unittest.TestCase):
    def test_blur_after_transmission(self):
        x=np.random.default_rng(0).random((128,128))
        p=radon(x,np.arange(15)*12).T
        expected=np.stack([f*gaussian_filter1d(np.exp(-.04*p),s,axis=1)
                           for s,f in [(.35,2000),(.95,20000)]])
        op=Counts(15,"cpu",torch.float64)
        a=torch.tensor(np.stack([x,x])[:,None],requires_grad=True)
        result=op(a,torch.tensor([0,1]),torch.tensor([2000.,20000.]))
        np.testing.assert_allclose(result.detach(),expected,rtol=1e-9)
        result.mean().backward()
        self.assertTrue(torch.isfinite(a.grad).all() and a.grad.abs().sum()>0)

    def test_neck_band(self):
        target=torch.zeros(1,1,128,128)
        target[:,:,63:66,35:93]=1
        w=band(target,torch.tensor([[[64,42],[64,86]]]))
        self.assertTrue(w[0,0,63,64])
        self.assertFalse(w[0,0,63,42])

    def test_transitions(self):
        y=np.array([1,0,1,0,1])
        r=compare(y,np.array([0,1,1,0,-1]),np.array([1,0,0,1,1]))
        for name in ("lost","invented","recovered","cleared","review"):
            self.assertEqual(r[name],1)
