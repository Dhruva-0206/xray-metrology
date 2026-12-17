"""Independent calibration and robustness banks for the frozen sequential readouts."""
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np

from src.adaptive import OUT as PRIOR, replay
from src.adaptive_bank import BASE, THETA, VISIBLE, SCALE, backproject, geometry, means
from src.shape_mix import propose

OUT = BASE/"outputs/stopping_v1"
HASH = "ff6387db930e8684e6c23549498126256bfe99e986acce0920bb7049abd4f858"
GROUPS = {"calibration":(40000,160),"nominal":(41000,240),"shift":(42000,240)}
ARMS = ("adaptive","uniform","random0","static")


def frozen():
    raw = (PRIOR/"models.json").read_bytes()
    if sha256(raw).hexdigest()!=HASH:
        raise ValueError("Readout digest mismatch")
    return json.loads(raw)


def simulate(spec):
    group,key,n = spec
    g = geometry(group,n,key)
    blur = float(g["blur"])
    transmission = [means(a,blur,1.) for a in g["clean"]]
    scans,counts = [],[]
    for flux in (2000,20000):
        for slot in range(2):
            bank = np.random.default_rng([41901,key,flux,slot]).poisson(
                flux*transmission[slot]).astype("int32")
            scans.append(backproject((-np.log(np.maximum(bank[:,VISIBLE],1)/flux)/SCALE).astype("f"),
                                     THETA[VISIBLE]))
            counts.append(bank)
    return np.stack(scans).astype("f"),np.stack(counts),blur,g["bridge"]


def trace(args):
    key,images,counts,blur = args
    cases = []
    for k,image in enumerate(images):
        mu,initial,_,_ = propose(image,blur,(2000,20000)[k//2],np.random.default_rng(0))
        root = np.sqrt(mu)
        order = np.random.default_rng([41902,key,k]).permutation(np.setdiff1d(np.arange(120),VISIBLE))
        paths = []
        for arm in ARMS:
            prior,h = replay(arm,root,mu,lambda j:counts[k][:,j],order)
            paths.append([initial,prior,*[d for j,d in h],*[j for j,d in h]])
        cases.append(paths)
    return cases


def main():
    import torch
    from src.train import ResidualCNN
    from src.freeze import LOCK, RUNS, digest
    frozen()
    path = RUNS/"42"/"image.pt"
    if digest(path)!=json.loads(LOCK.read_text())["checkpoints"]["42"]:
        raise ValueError("Checkpoint mismatch")
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(3)
    net = ResidualCNN().eval()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["weights"])
    with ProcessPoolExecutor(4) as pool,torch.inference_mode():
        for group,(first,size) in GROUPS.items():
            paths,labels = [],[]
            for start in range(0,size,20):
                batch = []
                specs = [(group,first+n,n) for n in range(start,start+20)]
                for (_,key,_),(x,counts,blur,y) in zip(specs,pool.map(simulate,specs)):
                    images = net(torch.from_numpy(x[:,None])).numpy()[:,0]
                    batch.append((key,images,counts,blur))
                    labels.append(np.tile(y,2))
                paths.extend(pool.map(trace,batch))
                print(group,len(paths),flush=True)
            np.savez(OUT/f"{group}.npz",paths=paths,labels=labels,keys=np.arange(first,first+size))


if __name__=="__main__":
    main()
