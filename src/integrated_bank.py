"""Causal measurement interface and reproducible checkpoint features."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src.adaptive import BUDGETS, VISIBLE, replay
from src.fit_surfaces import fit
from src.sensitivity_bank import saddle, contrast
from src.stopping_bank import ARMS, BASE, propose, simulate

OUT = BASE/"outputs/integrated_v1"
SETS = {"fit":(50000,400),"calibration":(51000,160),"temperature":(60000,160),
        "nominal":(61000,240),"shift":(62000,240)}


def acquire(arm,mu,initial,shape,flux,blur,read,order,decide=None):
    """read(index) returns one detector column. decide(budget, features) returns halt."""
    observed,rows = {},[]

    def fetch(index):
        if np.ndim(index):
            return np.column_stack([fetch(int(j)) for j in index])
        if index in observed:
            raise ValueError("Duplicate exposure")
        observed[index] = np.asarray(read(index)).copy()
        return observed[index]

    def checkpoint(prior,history):
        b = len(history)
        if b not in BUDGETS:
            return False
        idx = np.array(list(observed))
        counts = np.column_stack(list(observed.values()))
        delta = history[-1][1] if b else 0.
        row = np.array([initial,prior,delta,flux,blur,*shape,*contrast(mu[:,:,idx],counts)])
        rows.append(row)
        return decide is not None and decide(b,row)

    prior,h = replay(arm,np.sqrt(mu),mu,fetch,order,halt=checkpoint)
    if len(h)==10:
        checkpoint(prior,h)
    return np.stack(rows),list(observed)


def setup(image,flux,blur):
    mu,initial,_,_ = propose(image,blur,flux,np.random.default_rng(0))
    return mu,initial,saddle(image,fit(image))


def random_order(key,k):
    return np.random.default_rng([41902,key,k]).permutation(np.setdiff1d(np.arange(120),VISIBLE))


def extract(job):
    key,images,counts,blur,arms = job
    features,angles = [],[]
    for k,im in enumerate(images):
        flux = (2000,20000)[k//2]
        args = setup(im,flux,blur)
        batch = [acquire(arm,*args,flux,blur,lambda j:counts[k,:,j],random_order(key,k))
                 for arm in arms]
        features.append([x for x,_ in batch])
        angles.append([idx for _,idx in batch])
    return features,angles


def network():
    import torch
    from src.train import ResidualCNN
    from src.freeze import LOCK, RUNS, digest
    path = RUNS/"42"/"image.pt"
    if digest(path)!=json.loads(LOCK.read_text())["checkpoints"]["42"]:
        raise ValueError("Checkpoint mismatch")
    torch.set_num_threads(3)
    net = ResidualCNN().eval()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["weights"])
    return net


def main():
    import torch
    net = network()
    OUT.mkdir(exist_ok=False)
    with ProcessPoolExecutor(4) as pool,torch.inference_mode():
        for group,(first,size) in SETS.items():
            X,Y,A = [],[],[]
            arms = ARMS[:1] if group in ("fit","calibration") else ARMS
            for start in range(0,size,20):
                jobs = []
                specs = [(group,first+n,n) for n in range(start,start+20)]
                for (_,key,_),(x,counts,blur,y) in zip(specs,pool.map(simulate,specs)):
                    images = net(torch.from_numpy(x[:,None])).numpy()[:,0]
                    jobs.append((key,images,counts,blur,arms))
                    Y.append(np.tile(y,2))
                for features,angles in pool.map(extract,jobs):
                    X.append(features)
                    A.append(angles)
                print(group,len(X),flush=True)
            np.savez(OUT/f"{group}.npz",X=X,y=Y,angles=A,keys=np.arange(first,first+size))


if __name__=="__main__":
    main()
