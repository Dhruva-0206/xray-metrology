"""One-view pilot 2. Use only reconstructed geometry and observed rays for selection."""
import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.ndimage import gaussian_filter1d, rotate
from src.one_view import OUT as BANK, N, VISIBLE, AVAILABLE, THETA, SCALE, radon, evidence
from src.fit_surfaces import templates, support

OUT = BANK.parent/"shape_mix_v1"


def forward(lib,blur,flux,angles=THETA):
    # Rotate shared background once. Even central crop has the same rotation center.
    base = radon(lib[0].astype(float),angles)
    delta = lib.astype(float)-lib[0]
    row,col = np.nonzero(np.any(delta!=0,axis=0))
    span = int(np.ceil(np.hypot(row-63.5,col-63.5).max(initial=0)))+3
    if span>=64:
        return np.stack([flux*gaussian_filter1d(np.exp(-SCALE*radon(a.astype(float),angles)),
                                                 blur,axis=0) for a in lib])
    box = slice(64-span,64+span)
    patch = delta[:,box,box]
    line = np.broadcast_to(base,(12,*base.shape)).copy()
    for j,angle in enumerate(angles):
        line[:,box,j] += rotate(patch,angle,axes=(1,2),reshape=False,order=1).sum(1)
    return flux*gaussian_filter1d(np.exp(-SCALE*line),blur,axis=1)


def propose(image,blur,flux,rng):
    lib,pars = templates(image)
    mu = forward(lib,blur,flux)
    cost = np.square(lib-image).sum((1,2)).reshape(3,4)
    gap = cost[:,0].argmin()
    root = np.sqrt(mu).reshape(3,4,128,-1)
    distances = ((root[:,1:]-root[:,:1])**2).sum(2)
    axis = np.rad2deg(np.arctan2(pars[2],pars[3]))%180
    def best(score):
        return int(AVAILABLE[score[AVAILABLE].argmax()])
    choices = dict(random=int(rng.choice(AVAILABLE)),midpoint=4,
                   orientation=best(-abs((THETA-axis+90)%180-90)),
                   physics=best(distances[gap,1]),mean=best(distances.mean((0,1))),
                   worst=best(distances.min((0,1))),repeat=0)
    return mu,cost[:,0].min()-cost[:,1:].min(),gap,choices


def nll(mu,counts):
    # Relative negative Poisson log likelihood against a common open template.
    return (mu-mu[:1]-counts*np.log(mu/mu[:1])).sum(axis=tuple(range(1,mu.ndim)))


def run(n):
    rows = []
    with np.load(BANK/f"{n}.npz") as z:
        for k,image in enumerate(z["images"]):
            flux = (2000,20000)[k//2]
            mu,initial,gap,choices = propose(image,float(z["blur"]),flux,np.random.default_rng([31702,n,k]))
            # Policies committed before bank or repeat observations become available.
            bank = z["banks"][k]
            current = nll(mu[:,:,VISIBLE],bank[:,VISIBLE])
            pair = [4*gap,4*gap+2]
            single = current[pair[0]]-current[pair[1]]
            mix = float(support(current))
            for policy,j in choices.items():
                obs = z["repeat"][k] if policy=="repeat" else bank[:,j]
                inc = nll(mu[:,:,j],obs)
                rows.append(dict(scene=n,slot=k%2,flux=flux,policy=policy,index=j,initial=initial,
                                 single=single,mix=mix,one=evidence(mu[pair,:,j],obs),
                                 many=float(support(current+inc))-mix))
    return rows


def main():
    OUT.mkdir(exist_ok=False)
    with ProcessPoolExecutor(4) as pool,(OUT/"features.csv").open("x",newline="") as f:
        for n,rows in enumerate(pool.map(run,range(N))):
            if n==0:
                writer = csv.DictWriter(f,fieldnames=rows[0])
                writer.writeheader()
            writer.writerows(rows)
            if n%20==19:
                print("Completed",n+1,flush=True)


if __name__=="__main__":
    main()
