"""15-view features for matched interrupted-neck controls."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import map_coordinates

from src.fit_surfaces import templates, support
from src.material_bank import (ANGLES, BASE, NAMES, SCALE, backproject, controls,
                               gaussian_filter1d, geometry, network, radon)
from src.sensitivity_bank import saddle, contrast
from src.shape_mix import forward, nll

OUT = BASE/"outputs/neck_v2"
SETS = {"fit":(90000,320),"calibration":(91000,120),"nominal":(92000,160),"shift":(93000,160)}


def interrupted(lib,pars):
    """Remove estimated central neck occupancy and redistribute it to shoulders."""
    y,x = np.indices(lib.shape[1:])
    cy,cx,dy,dx,offset,gap = pars[:6]
    u = (y-cy)*dy+(x-cx)*dx-offset
    v = (y-cy)*dx-(x-cx)*dy
    half = np.clip(.4*gap,.25,.75)
    cut = np.clip(half+.5-abs(u),0,1)
    shoulder = (abs(u)>half+.5)&(abs(u)<8)&(abs(v)<10)
    out = lib.copy()
    for i in range(12):
        if i%4==0:
            continue
        removed = (lib[i]-lib[i-i%4])*cut
        out[i] -= removed
        zone = shoulder
        capacity = np.clip(1-lib[i,zone].astype(float),0,1)
        if capacity.sum()<removed.sum():
            zone = (abs(u)>half+.5)&(abs(u)<20)&(abs(v)<24)
            capacity = np.clip(1-lib[i,zone].astype(float),0,1)
        priority = (u[zone]**2+v[zone]**2).argsort(kind="stable")
        amount = capacity[priority].astype(float)
        if amount.sum()<removed.sum():
            raise ValueError("No shoulder capacity")
        add = np.clip(removed.sum()-(amount.cumsum()-amount),0,amount)
        out[i,zone] += add[np.argsort(priority)]
    return out


def path_strength(patch):
    """Largest minimum intensity on any four-neighbor path across a local strip."""
    best = np.full_like(patch,-np.inf,dtype=float)
    best[:,0] = patch[:,0]
    for _ in range(patch.size):
        pad = np.pad(best,1,constant_values=-np.inf)
        reach = np.maximum.reduce((pad[:-2,1:-1],pad[2:,1:-1],pad[1:-1,:-2],pad[1:-1,2:]))
        update = np.maximum(best,np.minimum(reach,patch))
        if np.array_equal(update,best):
            break
        best = update
    return best[:,-1].max()


def local(im,pars):
    y,x,dy,dx,center = pars[:5]
    u,v = np.meshgrid(np.arange(-6,6.01,.5)+center,np.arange(-3,3.01,.5))
    patch = map_coordinates(im,[y+dy*u+dx*v,x+dx*u-dy*v],order=1)
    profile = patch.max(0)
    return [path_strength(patch),profile[10:15].min(),profile[12],
            (profile[8]+profile[16])/2-profile[12],
            patch[:,12].mean(),patch[:,10:15].std()]


def features(im,raw,flux,blur):
    lib,pars = templates(im)
    cost = np.square(lib-im).sum((1,2)).reshape(3,4)
    initial = cost[:,0].min()-cost[:,1:].min()
    mu = forward(lib,blur,flux,ANGLES)
    rawcost = nll(mu,raw)
    base = [initial,float(support(rawcost)),0.,flux,blur,*saddle(im,pars),*contrast(mu,raw)]
    broken = interrupted(lib,pars)
    alt = forward(broken,blur,flux,ANGLES)
    diff = nll(alt,raw)-rawcost
    image_diff = np.square(broken-im).sum((1,2))-cost.ravel()
    extra = local(im,pars)
    for k in (1,2,3):
        ix = slice(k,None,4)
        signal = (mu[ix]-alt[ix])/np.sqrt(mu[ix])
        residual = (raw-(mu[ix]+alt[ix])/2)/np.sqrt(mu[ix])
        profile = (signal*residual).sum(1)/np.maximum(np.linalg.norm(signal,axis=1),1e-8)
        extra.extend([image_diff[ix].mean(),diff[ix].mean(),np.median(profile),
                      profile.std(),(profile>0).mean()])
    return base+extra


def simulate(spec):
    group,n = spec
    key = SETS[group][0]+n
    g = geometry(group,n,key)
    images = controls(g)[0]
    blur = float(g["blur"])
    scans,counts = [],[]
    signals = [gaussian_filter1d(np.exp(-SCALE*radon(im,ANGLES)),blur,axis=0) for im in images]
    for flux in (2000,20000):
        for i,signal in enumerate(signals):
            raw = np.random.default_rng([91901,key,flux,i]).poisson(signal*flux).astype("int32")
            scans.append(backproject((-np.log(np.maximum(raw,1)/flux)/SCALE).astype("f"),ANGLES))
            counts.append(raw)
    return np.stack(scans).astype("f"),np.stack(counts),blur


def extract(job):
    images,counts,blur = job
    return [features(im,raw,(2000,20000)[k//len(NAMES)],blur)
            for k,(im,raw) in enumerate(zip(images,counts))]


def main(resume=False):
    import torch
    net = network()
    OUT.mkdir(exist_ok=resume)
    with ProcessPoolExecutor(4) as pool,torch.inference_mode():
        for group,(first,size) in SETS.items():
            if resume and (OUT/f"{group}.npz").exists():
                from src.neck_score import data
                data(group)
                print("Reused complete bank",group,flush=True)
                continue
            rows = []
            for start in range(0,size,10):
                jobs = []
                for x,counts,blur in pool.map(simulate,[(group,n) for n in range(start,start+10)]):
                    images = net(torch.from_numpy(x[:,None])).numpy()[:,0]
                    jobs.append((images,counts,blur))
                rows.extend(pool.map(extract,jobs))
                if len(rows)%40==0:
                    print(group,len(rows),flush=True)
            np.savez(OUT/f"{group}.npz",X=np.array(rows).reshape(size,2,5,47),
                     keys=np.arange(first,first+size))


if __name__=="__main__":
    import sys
    main(sys.argv[1:]==["--resume"])
