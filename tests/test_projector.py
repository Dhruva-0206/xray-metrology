import unittest
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from src.pilot import radon
from src.projector import Projector, ANGLES, projection_loss


class ProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.op = Projector("cpu",torch.float64)

    def test_asymmetric_phantom_and_detector_edges(self):
        a = np.random.default_rng(3).random((128,128))
        ref = radon(a, ANGLES).T
        x = torch.tensor(np.stack([a,a]))[:,None]
        p = self.op.observe(x,torch.tensor([False,True])).numpy()
        np.testing.assert_allclose(p[0], ref, atol=1e-9)
        np.testing.assert_allclose(p[1], gaussian_filter1d(ref,.9,axis=1),atol=1e-9)

    def test_gradient_and_unobserved_angles(self):
        x = torch.ones((1,1,128,128), dtype=torch.float64, requires_grad=True)
        w = torch.zeros((1,60),dtype=torch.float64)
        w[:,::2] = 1/(30*128)
        p = torch.zeros((1,60,128), dtype=torch.float64)
        scans = (p, torch.tensor([True]), w)
        fn = lambda t: projection_loss(self.op,t,scans,torch.tensor([0]))
        loss = fn(x)
        loss.backward()
        p[:,1::2] = 1e4
        self.assertAlmostEqual(fn(x).item(),loss.item())
        d = torch.randn_like(x)
        approx = (fn(x+1e-4*d)-fn(x-1e-4*d))/2e-4
        self.assertAlmostEqual(approx.item(),(d*x.grad).sum().item(), places=6)
