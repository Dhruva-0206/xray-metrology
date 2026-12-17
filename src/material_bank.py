"""Counterfactual shape controls on the native 8x simulator lattice."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter1d

from src.bridge_v2 import BASE, GRID, THETA, SCALE, geometry, connected, radon, backproject
from src.integrated_bank import VISIBLE, network
from src.fit_surfaces import templates, support
from src.sensitivity_bank import saddle, contrast
from src.shape_mix import forward, nll

OUT = BASE/"outputs/material_v1"
GROUPS = {"nominal":80000,"shift":81000}
N = 240
NAMES = ("open","bridge","cut","flank","shaved")
ANGLES = THETA[VISIBLE]


def change(mask,allowed,priority,count,value):
    idx = np.flatnonzero(allowed & (mask!=value))
    if len(idx)<count:
        raise ValueError("Insufficient material capacity")
    use = idx[np.argsort(priority.ravel()[idx],kind="stable")[:count]]
    out = mask.copy()
    out.flat[use] = value
    return out


def controls(g):
    # 56 px central square contains both center seeds and every modification.
    start,end = 36,92
    span = end-start
    grid = start-.5+(np.arange(span*GRID)+.5)/GRID
    x0,y0 = g["origin_xy"]
    y,x = grid[:,None]-y0,grid[None,:]-x0
    a = np.deg2rad(g["angle_deg"])
    c,s = np.cos(a),np.sin(a)
    u,v = x*c+y*s,y*c-x*s
    gap,w = g["gap_px"],g["neck_px"]
    rx,ry,e = g["rx"],g["ry"],g["exponent"]
    cx = [-rx[0]-gap/2,rx[1]+gap/2]
    field = np.minimum(*[abs((u-cx[j])/rx[j])**e+abs(v/ry[j])**e for j in (0,1)])
    body = field<=1
    length = gap/2+3
    t = np.clip(u/length,-1,1)
    neck = (abs(u)<=length)&(abs(v-g["bend"]*np.sin(np.pi*t))<=w/2*(1+g["taper"]*t*t))
    bridge = body|neck
    extra = int(bridge.sum()-body.sum())
    half = min(.4*gap,.75)
    broken = bridge & (abs(u)>=half)
    lost = int(bridge.sum()-broken.sum())
    if min(lost,extra)<=0:
        raise ValueError("Empty intervention")
    # Favor vacant sites next to the shoulders of the broken neck.
    cut = change(broken,(abs(u)>=half)&(abs(u)<gap/2+6)&(abs(v)<10),
                 (abs(u)-half)**2+v*v,lost,True)
    flank_zone = (abs(v)>=6)&(abs(v)<12)&(abs(u)<gap/2+12)
    flank = change(body,flank_zone,field,extra,True)
    shaved = change(bridge,flank_zone,-field,extra,False)
    seeds = (g["centers_yx"]-start+.5)*GRID-.5
    images = []
    for j,mask in enumerate((body,bridge,cut,flank,shaved)):
        positive = j in (1,4)
        if connected(mask,seeds,diagonal=not positive)!=positive:
            raise ValueError("Invalid control topology")
        # Preserve surrounding pads and trace, including any in the crop corners.
        base = g["clean"][np.argmin(g["bridge"])].copy()
        roi = base[start:end,start:end]
        def pool(m):
            return m.reshape(span,GRID,span,GRID).mean((1,3))
        roi += (pool(mask)-pool(body)).astype("f")
        images.append(base)
    images = np.stack(images)
    np.testing.assert_array_equal(images[:2],g["clean"][np.argsort(g["bridge"])])
    mass = images.sum((1,2),dtype=float)
    if not (mass[0]==mass[4]<mass[1]==mass[2]==mass[3] and images.min()>=0 and images.max()<=1):
        raise ValueError("Invalid attenuation")
    return images,mass,extra/GRID**2,lost/GRID**2


def simulate(spec):
    group,n = spec
    key = GROUPS[group]+n
    g = geometry(group,n,key)
    images,mass,extra,lost = controls(g)
    blur = float(g["blur"])
    lines = np.stack([radon(a,ANGLES) for a in images])
    expected = gaussian_filter1d(np.exp(-SCALE*lines),blur,axis=1)
    scans,counts,totals = [],[],[]
    for flux in (2000,20000):
        for j,mu in enumerate(expected):
            rng = np.random.default_rng([81902,key,flux,j])
            raw = rng.poisson(mu*flux).astype("int32")
            sino = -np.log(np.maximum(raw,1)/flux)/SCALE
            scans.append(backproject(sino.astype("f"),ANGLES))
            counts.append(raw)
            totals.append(sino.sum(0).mean())
    return (np.stack(scans).astype("f"),np.stack(counts),blur,mass,extra,lost,
            totals,g["gap_px"],g["neck_px"],lines.sum(1).mean(1))


def extract(job):
    images,counts,blur = job
    rows = []
    for k,(im,raw) in enumerate(zip(images,counts)):
        flux = (2000,20000)[k//len(NAMES)]
        lib,pars = templates(im)
        cost = np.square(lib-im).sum((1,2)).reshape(3,4)
        initial = cost[:,0].min()-cost[:,1:].min()
        mu = forward(lib,blur,flux,ANGLES)
        prior = float(support(nll(mu,raw)))
        rows.append([initial,prior,0.,flux,blur,*saddle(im,pars),*contrast(mu,raw)])
    return rows


def main():
    import torch
    net = network()
    OUT.mkdir(exist_ok=False)
    with ProcessPoolExecutor(4) as pool, torch.inference_mode():
        for group,first in GROUPS.items():
            rows,meta = [],[]
            for start in range(0,N,10):
                jobs = []
                for x,counts,blur,*data in pool.map(simulate,[(group,n) for n in range(start,start+10)]):
                    im = net(torch.from_numpy(x[:,None])).numpy()[:,0]
                    jobs.append((im,counts,blur))
                    meta.append(data)
                rows.extend(pool.map(extract,jobs))
                if len(rows)%40==0:
                    print(group,len(rows),flush=True)
            fields = ("mass","extra","lost","totals","gap","width","line_integral")
            np.savez(OUT/f"{group}.npz",X=np.array(rows).reshape(N,2,len(NAMES),26),
                     keys=np.arange(first,first+N),**dict(zip(fields,zip(*meta),strict=True)))


if __name__=="__main__":
    main()
