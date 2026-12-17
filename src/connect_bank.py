"""Canonical neck patches (and locked neck features) for matched connectivity controls.

python -m src.connect_bank <set>   with sets defined in SETS.
Each scene yields five controls (open, bridge, central cut, flank deposit, shaved)
at two fluxes. Unseen interruption shapes use src.unseen_bank.variants.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.ndimage import map_coordinates

from src.material_bank import (ANGLES, BASE, SCALE, backproject, controls, gaussian_filter1d,
                               geometry, network, radon)
from src.neck_bank import features

OUT = BASE/"outputs/connect_v1"
# name: (first key, scenes, domain, variant family, compute locked neck features)
SETS = {"pilot_train":(132000,1200,"nominal","controls",False),
        "pilot_nominal":(134000,160,"nominal","controls",True),
        "pilot_shift":(135000,160,"shift","controls",True),
        "train":(140000,2400,"nominal","controls",True),
        "calibration":(143000,200,"nominal","controls",True),
        "central_nominal":(144000,200,"nominal","controls",True),
        "central_shift":(145000,200,"shift","controls",True),
        "unseen_nominal":(146000,150,"nominal","unseen",True),
        "unseen_shift":(147000,150,"shift","unseen",True)}
RETRY = 100000
U = np.arange(-20,20.01,.5)
V = np.arange(-8,8.01,.5)


def patch(image,centers):
    """Sample along the joint axis (u) and across it (v), centred between the joints."""
    c0,c1 = np.asarray(centers,float)
    mid = (c0+c1)/2
    d = (c1-c0)/np.linalg.norm(c1-c0)
    n = np.array([-d[1],d[0]])
    uu,vv = np.meshgrid(U,V)
    yx = mid[:,None,None]+d[:,None,None]*uu+n[:,None,None]*vv
    return map_coordinates(image,yx,order=1,mode="nearest").astype("f")


def build(domain,family,n,key):
    if family=="controls":
        g = geometry(domain,n,key)
        return g,controls(g)[0]
    from src.unseen_bank import variants
    design = 40*(n//30)+10+n%30   # gap bands above 1.5 px only
    g = geometry(domain,design,key)
    return g,variants(g,key)[0]


def scene(name,n):
    """Outcome-blind replacement: key + RETRY * attempt after a generator validity failure."""
    first,_,domain,family,_ = SETS[name]
    for attempt in range(6 if not name.startswith("pilot") else 1):
        key = first+n+RETRY*attempt
        try:
            return (key,*build(domain,family,n,key))
        except ValueError as error:
            print("replace",name,first+n,attempt,error,flush=True)
    raise ValueError("No valid geometry")


def simulate(job):
    name,n = job
    key,g,images = scene(name,n)
    blur = float(g["blur"])
    signals = [gaussian_filter1d(np.exp(-SCALE*radon(im,ANGLES)),blur,axis=0) for im in images]
    scans,counts = [],[]
    for flux in (2000,20000):
        for j,signal in enumerate(signals):
            raw = np.random.default_rng([132901,key,flux,j]).poisson(signal*flux).astype("int32")
            scans.append(backproject((-np.log(np.maximum(raw,1)/flux)/SCALE).astype("f"),ANGLES))
            counts.append(raw)
    return np.stack(scans).astype("f"),np.stack(counts),blur,g["centers_yx"],[g["gap_px"],g["neck_px"],key]


def extract(job):
    images,counts,blur,k = job
    return [features(im,raw,(2000,20000)[i//k],blur) for i,(im,raw) in enumerate(zip(images,counts))]


def main(name):
    import torch
    first,size,_,_,neck = SETS[name]
    OUT.mkdir(exist_ok=True)
    path = OUT/f"{name}.npz"
    if path.exists():
        raise FileExistsError(path)
    net = network()
    P,F,M = [],[],[]
    with ProcessPoolExecutor(4) as pool,torch.inference_mode():
        for start in range(0,size,20):
            jobs = []
            for fbp,counts,blur,centers,meta in pool.map(simulate,[(name,n) for n in range(start,min(start+20,size))]):
                im = net(torch.from_numpy(fbp[:,None])).numpy()[:,0]
                P.append([[patch(a,centers),patch(b,centers)] for a,b in zip(fbp,im)])
                M.append(meta)
                jobs.append((im,counts,blur,len(fbp)//2))
            if neck:
                F.extend(pool.map(extract,jobs))
            print(name,len(P),flush=True)
    k = len(P[0])//2
    P = np.array(P,dtype="f").reshape(size,2,k,2,len(V),len(U))
    extra = dict(neck=np.array(F).reshape(size,2,k,47)) if neck else {}
    np.savez(path,patches=P,meta=np.array(M),keys=np.arange(first,first+size),**extra)


if __name__=="__main__":
    main(sys.argv[1])
