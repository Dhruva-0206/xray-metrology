"""Score fresh scenes for threshold-only versus added measurements.

Run python -m src.threshold_bank calibration, lock cutoffs, then
python -m src.threshold_bank test.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from src.acquisition_cost import HASH
from src.adaptive import replay, VISIBLE
from src.integrated import locked
from src.integrated_bank import BASE, network, setup
from src.one_view import means, THETA, SCALE, backproject, geometry
from src.photon_bank import repeats
from src.sensitivity_bank import contrast
from src.shape_mix import nll, support

OUT = BASE/"outputs/threshold_v1"
STAGES = {"calibration":{"nominal":(120000,200),"shift":(120500,200)},
          "test":{"nominal":(121000,400),"shift":(122000,400)}}
ARMS = ("scout","concentrated","repeat","adaptive")
MODEL = {"scout":0,"concentrated":0,"repeat":5,"adaptive":5}
SEEDS = (121901,121902)


def simulate(job):
    group,n,key = job
    g = geometry(group,n,key)
    blur = float(g["blur"])
    ideal = [means(a,blur,1.) for a in g["clean"]]
    images,cases = [],[]
    for flux in (2000,20000):
        for slot in (0,1):
            rng = np.random.default_rng([SEEDS[0],key,flux,slot])
            mu = ideal[slot].astype(float)*flux
            bank = rng.poisson(mu)
            repeat = rng.poisson(mu[:,repeats(key)])
            high = bank[:,VISIBLE]+rng.poisson(mu[:,VISIBLE]*(2/3))
            for raw,f in ((bank[:,VISIBLE],flux),(high,flux*5/3)):
                sino = -np.log(np.maximum(raw,1)/f)/SCALE
                images.append(backproject(sino.astype("f"),THETA[VISIBLE]))
            cases.append((flux,bank,repeat,high))
    return np.stack(images).astype("f"),cases,blur,g["bridge"],float(g["neck_px"])


def extract(job):
    key,images,cases,blur = job
    rows,paths = [],[]
    for k,(flux,bank,repeat,high) in enumerate(cases):
        mu,initial,shape = setup(images[2*k],flux,blur)
        obs = bank[:,VISIBLE]
        start = nll(mu[:,:,VISIBLE],obs)
        prior = float(support(start))
        order = np.random.default_rng([SEEDS[1],key,k]).permutation(np.setdiff1d(np.arange(120),VISIBLE))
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


def keys():
    return [k for stage in STAGES.values() for first,n in stage.values() for k in range(first,first+n)]


def main(stage):
    import torch
    models,_ = locked(HASH)
    net = network()
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool,torch.inference_mode():
        for group,(first,size) in STAGES[stage].items():
            path = OUT/f"{stage}_{group}.npz"
            if path.exists():
                raise FileExistsError(path)
            X,Y,P,W = [],[],[],[]
            for start in range(0,size,10):
                jobs = []
                sims = pool.map(simulate,[(group,n,first+n) for n in range(start,start+10)])
                for n,(x,cases,blur,y,width) in enumerate(sims,start):
                    images = net(torch.from_numpy(x[:,None])).numpy()[:,0]
                    jobs.append((first+n,images,cases,blur))
                    Y.append(np.tile(y,2))
                    W.append(width)
                for rows,paths in pool.map(extract,jobs):
                    X.append(rows)
                    P.append(paths)
                if len(X)%40==0:
                    print(stage,group,len(X),flush=True)
            x = np.array(X).reshape(size,4,len(ARMS),26)
            paths = np.array(P).reshape(size,4,len(ARMS),25)
            validate(paths)
            scores = np.stack([models[MODEL[a]].decision_function(x[:,:,i].reshape(-1,26)).reshape(size,4)
                               for i,a in enumerate(ARMS)],axis=2)
            np.savez(path,features=x,paths=paths,y=np.array(Y),neck=np.array(W),arms=ARMS,
                     scores=scores,keys=np.arange(first,first+size))


if __name__=="__main__":
    main(sys.argv[1])
