"""Same 25 adaptive observations, extra local shape and count features."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import map_coordinates

from src.adaptive import replay, VISIBLE
from src.fit_surfaces import fit
from src.stopping_bank import BASE, simulate, frozen, propose

OUT = BASE/"outputs/sensitivity_v1"
SETS = {"fit":(50000,400),"calibration":(51000,160),"nominal":(52000,240),"shift":(53000,240)}


def saddle(image,pars):
    y,x,dy,dx,center,gap = pars[:6]
    u,v = np.meshgrid(np.arange(-5,5.1,.5)+center,np.arange(-6,6.1,.5))
    patch = map_coordinates(image,[y+dy*u+dx*v,x+dx*u-dy*v],order=1)
    valleys = patch.min(1)
    core = valleys[8:17]
    flank = np.r_[valleys[:6],valleys[-6:]]
    return [gap,core.max(),core.mean(),core.std(),flank.mean(),
            core.max()-flank.mean(),core.mean()-flank.mean(),
            patch[8:17].max(0).min(),float(pars[-1])]


def contrast(mu,counts):
    # Project away constant and linear detector trends from neck signatures.
    open_mu = mu[::4].mean(0)
    base = (counts-open_mu)/np.sqrt(open_mu)
    grid = np.arange(len(counts))-63.5
    mask = abs(grid)<16
    design = np.column_stack((np.ones(mask.sum()),grid[mask]))
    residual = np.eye(mask.sum())-design@np.linalg.pinv(design)
    out = []
    for width in (1,2,3):
        signature = (mu[width::4].mean(0)-open_mu)/np.sqrt(open_mu)
        w = residual@signature[mask]
        score = (w*base[mask]).sum(0)/np.maximum(np.linalg.norm(w,axis=0),1e-8)
        out.extend([score.mean(),np.median(score),score.std(),(score>0).mean()])
    return out


def extract(job):
    images,counts,blur = job
    features = []
    for k,im in enumerate(images):
        flux = (2000,20000)[k//2]
        mu,initial,_,_ = propose(im,blur,flux,np.random.default_rng(0))
        prior,h = replay("adaptive",np.sqrt(mu),mu,lambda j:counts[k][:,j],None)
        indices = np.r_[VISIBLE,[j for j,d in h]]
        features.append([initial,prior,h[-1][1],flux,blur,*saddle(im,fit(im)),
                         *contrast(mu[:,:,indices],counts[k][:,indices])])
    return features


def main():
    import json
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
        for group,(first,size) in SETS.items():
            X,Y = [],[]
            for start in range(0,size,20):
                jobs = []
                specs = [(group,first+n,n) for n in range(start,start+20)]
                for x,counts,blur,y in pool.map(simulate,specs):
                    images = net(torch.from_numpy(x[:,None])).numpy()[:,0]
                    jobs.append((images,counts,blur))
                    Y.append(np.tile(y,2))
                X.extend(pool.map(extract,jobs))
                print(group,len(X),flush=True)
            np.savez(OUT/f"{group}.npz",X=X,y=Y,keys=np.arange(first,first+size))


if __name__=="__main__":
    main()
