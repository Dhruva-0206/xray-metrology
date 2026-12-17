"""Fresh paired interruption shapes. No new fits or threshold selection."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from src.material_bank import (BASE, GRID, VISIBLE, ANGLES, SCALE, backproject, change,
                               connected, controls, gaussian_filter1d, geometry, radon, network)
from src.neck_bank import features
from src.neck_score import load_models

LOCK = "2a7428786ee80b1bec719512eaab85927fbaf452663dbcea3fafa7d2c34e92ee"
OUT = BASE/"outputs/unseen_v1"
GROUPS = {"nominal":100000,"shift":101000}
N = 150
SHAPES = ("center","offset","oblique","wave","double")
MODES = ("local","flank")
NAMES = ("open","bridge","trained_cut","deposit","shaved")+tuple(
    f"{shape}_{mode}" for shape in SHAPES for mode in MODES)


def scene(group,n):
    # Cycle only the three gap bands above 1.5 px. No outcome-based exclusions.
    design = 40*(n//30)+10+n%30
    return geometry(group,design,GROUPS[group]+n)


def slits(u,v,gap,sign,phase):
    amp = min(.5,.2*gap)
    yield abs(u)<.375
    yield abs(u-sign*.2*gap)<.375
    yield abs(u-sign*np.clip(.35*v,-amp,amp))<.375
    yield abs(u-amp*np.sin(2*v+phase))<.375
    yield abs(abs(u)-.25*gap)<.1875


def variants(g,key):
    originals,mass,_,_ = controls(g)
    grid = 35.5+(np.arange(56*GRID)+.5)/GRID
    x0,y0 = g["origin_xy"]
    y,x = grid[:,None]-y0,grid[None,:]-x0
    a = np.deg2rad(g["angle_deg"])
    u,v = x*np.cos(a)+y*np.sin(a),y*np.cos(a)-x*np.sin(a)
    gap,w = g["gap_px"],g["neck_px"]
    if gap<1.5:
        raise ValueError("Gap too small for controlled interruptions")
    rx,ry,e = g["rx"],g["ry"],g["exponent"]
    cx = [-rx[0]-gap/2,rx[1]+gap/2]
    field = np.minimum(*[abs((u-cx[j])/rx[j])**e+abs(v/ry[j])**e for j in (0,1)])
    body = field<=1
    t = np.clip(u/(gap/2+3),-1,1)
    bridge = body|((abs(u)<=gap/2+3)&(abs(v-g["bend"]*np.sin(np.pi*t))<=w/2*(1+g["taper"]*t*t)))
    seeds = (g["centers_yx"]-36+.5)*GRID-.5
    rng = np.random.default_rng([101901,key])
    sign,phase = rng.choice([-1,1]),rng.uniform(0,2*np.pi)
    result,lost = list(originals),[]
    for slit in slits(u,v,gap,sign,phase):
        if np.any(body&slit):
            raise ValueError("Cut enters joint body")
        broken = bridge & ~slit
        count = int(bridge.sum()-broken.sum())
        if count<=0:
            raise ValueError("Empty intervention")
        lost.append(count/GRID**2)
        for mode in MODES:
            if mode=="local":
                zone = (abs(u)<gap/2+6)&(abs(v)<10)
                priority = u*u+v*v
            else:
                zone = (abs(v)>=6)&(abs(v)<12)&(abs(u)<gap/2+12)
                priority = field
            mask = change(broken,zone&~slit,priority,count,True)
            if connected(mask,seeds,True) or mask.sum()!=bridge.sum() or np.any(mask&slit):
                raise ValueError("Invalid control")
            im = originals[1].copy()
            delta = mask.astype(float)-bridge
            im[36:92,36:92] += delta.reshape(56,GRID,56,GRID).mean((1,3))
            if im.sum(dtype=float)!=mass[1] or im.min()<0 or im.max()>1:
                raise ValueError("Raster attenuation mismatch")
            result.append(im)
    return np.stack(result),lost,sign,phase


def simulate(job):
    group,n = job
    key = GROUPS[group]+n
    g = scene(group,n)
    images,lost,sign,phase = variants(g,key)
    blur = g["blur"]
    scans,counts = [],[]
    signals = [gaussian_filter1d(np.exp(-SCALE*radon(im,ANGLES)),blur,axis=0) for im in images]
    for flux in (2000,20000):
        for j,signal in enumerate(signals):
            raw = np.random.default_rng([101902,key,flux,j]).poisson(signal*flux).astype("int32")
            scans.append(backproject((-np.log(np.maximum(raw,1)/flux)/SCALE).astype("f"),ANGLES))
            counts.append(raw)
    return np.stack(scans).astype("f"),np.stack(counts),blur,[g["gap_px"],g["neck_px"],sign,phase,*lost]


def extract(job):
    images,counts,blur = job
    return [features(im,raw,(2000,20000)[k//len(NAMES)],blur)
            for k,(im,raw) in enumerate(zip(images,counts))]


def main():
    import torch
    load_models(LOCK)
    net = network()
    OUT.mkdir(exist_ok=False)
    with ProcessPoolExecutor(4) as pool,torch.inference_mode():
        for group,first in GROUPS.items():
            rows,meta = [],[]
            for start in range(0,N,10):
                jobs = []
                for x,counts,blur,info in pool.map(simulate,[(group,n) for n in range(start,start+10)]):
                    im = net(torch.from_numpy(x[:,None])).numpy()[:,0]
                    jobs.append((im,counts,blur))
                    meta.append(info)
                rows.extend(pool.map(extract,jobs))
                print(group,len(rows),flush=True)
            np.savez(OUT/f"{group}.npz",X=np.array(rows).reshape(N,2,len(NAMES),47),
                     keys=np.arange(first,first+N),meta=meta,names=NAMES)


if __name__=="__main__":
    main()
