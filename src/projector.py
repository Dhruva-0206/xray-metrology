"""Differentiable parallel-beam line sums for synthetic_v1 only."""
from pathlib import Path
from itertools import product
import numpy as np
import torch
import torch.nn.functional as F

SETTINGS = np.array(list(product((30, 60), (0., .9), (.15, .8))))
ANGLES = np.arange(60)*3.


class Projector:
    def __init__(self, device, dtype=torch.float32):
        # Inverse rotation about (63.5, 63.5), as in scipy.ndimage.rotate.
        y, x = np.indices((128,128)) - 63.5
        a = np.deg2rad(ANGLES[:,None,None])
        c, s = np.cos(a), np.sin(a)
        coords = np.stack((c*x-s*y, s*x+c*y), axis=-1)/63.5
        coords[np.abs(coords)>1+1e-10] = 3  # SciPy constant padding
        self.grid = torch.as_tensor(coords.reshape(1,-1,128,2), device=device, dtype=dtype)
        # Half-sample symmetric detector extension for Gaussian sigma 0.9.
        kernel = np.exp(-.5*(np.arange(-4,5)/.9)**2)
        matrix = np.pad(np.eye(128), ((4,4),(0,0)), mode="symmetric")
        blur = sum(w*matrix[k:k+128] for k,w in enumerate(kernel/kernel.sum()))
        self.blur = torch.as_tensor(blur, device=device, dtype=dtype)

    def __call__(self, images):
        # Treat batch elements as channels to share one sampling grid.
        rotated = F.grid_sample(images.transpose(0,1), self.grid, align_corners=True)
        return rotated.reshape(len(images),60,128,128).sum(2)

    def observe(self, images, blurred):
        p = self(images)
        return torch.where(blurred[:,None,None], p @ self.blur.T, p)


def measurements(root, ids):
    values = np.zeros((len(ids),60,128), dtype=np.float32)
    settings = SETTINGS[ids[:,1]]
    np.testing.assert_array_equal(ids[:,0], np.repeat(ids[::8,0],8))
    np.testing.assert_array_equal(ids[:,1], np.arange(len(ids))%8)
    for pos, i in enumerate(ids[::8,0]):
        with np.load(root/"train"/f"{i:04}.npz") as z:
            np.testing.assert_array_equal(z["settings"], SETTINGS)
            np.testing.assert_array_equal(z["theta"], ANGLES)
            for j, (views, _, _) in enumerate(SETTINGS):
                values[pos*8+j, ::60//int(views)] = z[f"projection_{j}"].T
    valid = (np.arange(60)[None,:]%2 == 0) | (settings[:,0:1]==60)
    weights = valid / (settings[:,0:1]*settings[:,2:3]*128)
    return (torch.from_numpy(values).cuda(), torch.from_numpy(settings[:,1]>0).cuda(),
            torch.from_numpy(weights.astype("f")).cuda())


def projection_loss(operator, prediction, scans, idx):
    observed, blurred, weights = scans
    residual = operator.observe(prediction, blurred[idx])-observed[idx]
    return (residual.abs().sum(-1)*weights[idx]).sum()/len(idx)


def check(root=Path("/data/synthetic_v1")):
    op = Projector("cuda")
    ids = np.array(list(product(range(4),range(8))))
    scans = measurements(root, ids)
    with np.load(root/"train/0000.npz") as z:
        x = torch.tensor(z["clean"], device="cuda")[None,None]
        ref = torch.tensor(z["ideal"].T, device="cuda")
    delta = (op(x)[0]-ref).abs().max().item()
    print("Maximum clean line error", delta, flush=True)
    assert delta < .001
    images = []
    for i in range(4):
        with np.load(root/"train"/f"{i:04}.npz") as z:
            images.append(z["clean"])
    batch = torch.tensor(np.stack(images),device="cuda")[:,None].repeat_interleave(8,0)
    for j in range(8):
        idx = torch.arange(j,32,8,device="cuda")
        value = projection_loss(op, batch[idx], scans, idx).item()
        print(j, "mean absolute standardized residual", value)
        assert .75 < value < .85
    batch.requires_grad_()
    loss = projection_loss(op,batch,scans,torch.arange(32,device="cuda"))
    loss.backward()
    assert torch.isfinite(batch.grad).all() and batch.grad.abs().sum() > 0


if __name__ == "__main__":
    check()

