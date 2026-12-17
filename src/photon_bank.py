"""Compare ten new angles with ten repeats at equal expected incident fluence."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from src.acquisition_cost import HASH
from src.adaptive import replay, VISIBLE
from src.integrated import locked, decide
from src.integrated_bank import BASE, network, setup
from src.one_view import means, THETA, SCALE, backproject, geometry
from src.shape_mix import nll, support
from src.sensitivity_bank import contrast
from src.sensitivity_diagnosis import save

OUT = BASE/"outputs/photon_v1"
GROUPS = {"nominal":110000,"shift":111000}
N = 160
ARMS = ("scout","concentrated","repeat","adaptive","uniform","static","random0")


def repeats(key):
    return VISIBLE[(np.arange(10)*15//10+key)%15]


def simulate(job):
    group,n = job
    key = GROUPS[group]+n
    g = geometry(group,n,key)
    blur = float(g["blur"])
    ideal = [means(a,blur,1.) for a in g["clean"]]
    images,cases = [],[]
    for flux in (2000,20000):
        for slot in (0,1):
            rng = np.random.default_rng([111901,key,flux,slot])
            mu = ideal[slot].astype(float)*flux
            bank = rng.poisson(mu)
            repeat = rng.poisson(mu[:,repeats(key)])
            high = bank[:,VISIBLE]+rng.poisson(mu[:,VISIBLE]*(2/3))
            for raw,f in ((bank[:,VISIBLE],flux),(high,flux*5/3)):
                sino = -np.log(np.maximum(raw,1)/f)/SCALE
                images.append(backproject(sino.astype("f"),THETA[VISIBLE]))
            cases.append((flux,bank,repeat,high))
    return np.stack(images).astype("f"),cases,blur,g["bridge"]


def extract(job):
    key,images,cases,blur = job
    rows,paths = [],[]
    for k,(flux,bank,repeat,high) in enumerate(cases):
        mu,initial,shape = setup(images[2*k],flux,blur)
        obs = bank[:,VISIBLE]
        start = nll(mu[:,:,VISIBLE],obs)
        prior = float(support(start))
        order = np.random.default_rng([111902,key,k]).permutation(np.setdiff1d(np.arange(120),VISIBLE))
        for arm in ARMS:
            if arm=="concentrated":
                rich,image,local = setup(images[2*k+1],flux*5/3,blur)
                m = rich[:,:,VISIBLE]
                row = [image,float(support(nll(m,high))),0.,flux*5/3,blur,*local,*contrast(m,high)]
                ids = VISIBLE
            else:
                if arm=="repeat":
                    added = repeats(key)
                    raw = np.column_stack((obs,repeat))
                elif arm=="scout":
                    added = np.empty(0,dtype=int)
                    raw = obs
                else:
                    _,history = replay(arm,np.sqrt(mu),mu,lambda j:bank[:,j],order)
                    added = np.array([j for j,_ in history])
                    raw = np.column_stack((obs,bank[:,added]))
                ids = np.r_[VISIBLE,added]
                current = start.copy()
                for j,index in enumerate(added):
                    current += nll(mu[:,:,index],raw[:,15+j])
                row = [initial,prior,float(support(current))-prior,flux,blur,*shape,
                       *contrast(mu[:,:,ids],raw)]
            rows.append(row)
            paths.append(np.pad(ids,(0,25-len(ids)),constant_values=-1))
    return rows,paths


def validate(paths):
    if not (paths[...,:15]==VISIBLE).all():
        raise ValueError("Scout mismatch")
    for i,name in enumerate(ARMS):
        a = paths[...,i,:].reshape(-1,25)
        length = 15 if name in ("scout","concentrated") else 25
        if np.any(a[:,length:]!=-1) or np.any((a[:,:length]<0)|(a[:,:length]>=120)):
            raise ValueError(name)
        if name=="repeat":
            if not np.isin(a[:,15:],VISIBLE).all() or (np.diff(np.sort(a[:,15:]),axis=1)==0).any():
                raise ValueError("Bad repeat")
        elif (np.diff(np.sort(a[:,:length]),axis=1)==0).any():
            raise ValueError("Duplicate new angle")


def main():
    import torch
    models,record = locked(HASH)
    net = network()
    OUT.mkdir(exist_ok=False)
    with ProcessPoolExecutor(4) as pool,torch.inference_mode():
        for group,first in GROUPS.items():
            X,Y,P = [],[],[]
            for start in range(0,N,10):
                jobs = []
                for n,(x,cases,blur,y) in enumerate(pool.map(simulate,[(group,n) for n in range(start,start+10)]),start):
                    images = net(torch.from_numpy(x[:,None])).numpy()[:,0]
                    jobs.append((first+n,images,cases,blur))
                    Y.append(np.tile(y,2))
                for rows,paths in pool.map(extract,jobs):
                    X.append(rows)
                    P.append(paths)
                if len(X)%40==0:
                    print(group,len(X),flush=True)
            x = np.array(X).reshape(N,4,len(ARMS),26)
            paths = np.array(P).reshape(N,4,len(ARMS),25)
            validate(paths)
            calls = []
            for i,name in enumerate(ARMS):
                j = 0 if name in ("scout","concentrated") else 5
                z = models[j].decision_function(x[:,:,i].reshape(-1,26)).reshape(N,4)
                calls.append(decide(z,j,record,.95)[0])
            np.savez(OUT/f"{group}.npz",features=x,paths=paths,y=Y,arms=ARMS,
                     calls=np.stack(calls,axis=2),keys=np.arange(first,first+N))


if __name__=="__main__":
    main()
