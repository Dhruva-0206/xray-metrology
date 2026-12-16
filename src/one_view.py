"""One-step V3 development pilot. No V2 holdout or future V3 test access."""
import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.ndimage import gaussian_filter1d
from src.bridge_v2 import BASE, THETA, SCALE, geometry, radon, backproject
from src.fit_surfaces import templates

OUT = BASE/"outputs/one_view_v1"
VISIBLE = np.arange(0,120,8)
AVAILABLE = np.setdiff1d(np.arange(120),VISIBLE)
N = 160


def means(a, blur, flux):
    return flux*gaussian_filter1d(np.exp(-SCALE*radon(a,THETA)),blur,axis=0)


def separation(mu):
    return ((np.sqrt(mu[1])-np.sqrt(mu[0]))**2).sum(0)


def plan(image, blur, flux, rng):
    # Only the initial reconstruction, scanner settings and random tie input.
    lib, pars = templates(image)
    cost = np.square(lib-image).sum((1,2)).reshape(3,4)
    initial = cost[:,0].min()-cost[:,1:].min()
    gap = cost[:,0].argmin()
    # Compare a matched open and 1.6 px neck, without privileged templates.
    mu = np.stack([means(lib[4*gap+j],blur,flux) for j in (0,2)])
    axis = np.rad2deg(np.arctan2(pars[2],pars[3])) % 180
    dist = abs((THETA[AVAILABLE]-axis+90)%180-90)
    choices = dict(random=int(rng.choice(AVAILABLE)),midpoint=4,
                   orientation=int(AVAILABLE[dist.argmin()]),
                   physics=int(AVAILABLE[separation(mu)[AVAILABLE].argmax()]))
    return initial,mu,choices,pars[-1]


def evidence(mu, obs):
    return float(np.sum(obs*np.log(mu[1]/mu[0]) - (mu[1]-mu[0])))


def simulate(n):
    g = geometry("development",n,10000+n)
    blur = g["blur"]
    clean = g["clean"]
    true = np.stack([means(a,blur,1.) for a in clean])
    cases = []
    for flux in (2000,20000):
        for slot in (0,1):
            rng = np.random.default_rng([31701,n,flux,slot])
            bank = rng.poisson(true[slot]*flux).astype(np.int32)
            repeat = rng.poisson(true[slot,:,0]*flux)
            x = backproject((-np.log(np.maximum(bank[:,VISIBLE],1)/flux)/SCALE).astype("f"),THETA[VISIBLE])
            cases.append((x,bank,repeat))
    return np.stack([a for a,_,_ in cases]).astype("f"),np.stack([b for _,b,_ in cases]),np.stack([r for _,_,r in cases]),true,g["bridge"],blur


def score(n):
    with np.load(OUT/f"{n}.npz") as z:
        images = z["images"]
        banks, repeat, true, labels, blur = (z[k] for k in ("banks","repeat","true","labels","blur"))
    result = []
    for k,image in enumerate(images):
        flux = (2000,20000)[k//2]
        initial,mu,choices,weak = plan(image,float(blur),flux,np.random.default_rng([31702,n,k]))
        # The known-shape diagnostic never supplies templates to the real selector.
        choices["oracle_angle"] = int(AVAILABLE[separation(true)[AVAILABLE].argmax()])
        choices["repeat"] = 0
        for policy,idx in choices.items():
            obs = repeat[k] if policy=="repeat" else banks[k,:,idx]
            delta = evidence(mu[:,:,idx],obs)
            result.append(dict(scene=n,flux=flux,slot=k%2,bridge=labels[k%2],policy=policy,
                               index=idx,initial=initial,extra=delta,weak=int(weak)))
    return result


def main():
    import torch
    from src.train import ResidualCNN
    from src.freeze import LOCK, digest
    import json
    OUT.mkdir(exist_ok=False)
    path = BASE/"outputs/bridge_models/42/image.pt"
    assert digest(path)==json.loads(LOCK.read_text())["checkpoints"]["42"]
    torch.set_num_threads(3)
    net = ResidualCNN().eval()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["weights"])
    with ProcessPoolExecutor(4) as pool, torch.inference_mode():
        for n,(x,bank,repeat,true,labels,blur) in enumerate(pool.map(simulate,range(N))):
            y = net(torch.from_numpy(x[:,None])).numpy()[:,0]
            np.savez(OUT/f"{n}.npz",images=y,banks=bank,repeat=repeat,true=true,labels=labels,blur=blur)
            if n%40==39:
                print("generated",n+1,flush=True)
        with (OUT/"decisions.csv").open("x",newline="") as f:
            for n,rows in enumerate(pool.map(score,range(N))):
                if n==0:
                    writer = csv.DictWriter(f,fieldnames=rows[0])
                    writer.writeheader()
                writer.writerows(rows)
                if n%40==39:
                    print("scored",n+1,flush=True)


if __name__=="__main__":
    main()
