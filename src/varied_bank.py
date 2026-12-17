"""Varied interruption shapes, a count-domain view and an exact ideal-observer reference.

python -m src.varied_bank <set>
"""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from src.connect_bank import U, V, patch
from src.material_bank import (ANGLES, BASE, GRID, SCALE, backproject, change, connected, controls,
                               gaussian_filter1d, geometry, network, radon)
from src.neck_bank import features

OUT = BASE/"outputs/varied_v1"
# name: (first key, scenes, domain, compute locked neck features)
SETS = {"dev_train":(150000,1200,"nominal",False),
        "dev_nominal":(152000,150,"nominal",True),
        "dev_shift":(153000,150,"shift",True),
        "dev_ray":(154000,150,"nominal",True,"ray"),
        "dev_fan":(155000,150,"nominal",True,"fan"),
        "dev_physics":(156000,150,"nominal",True,"physics"),
        "dev_locate":(157000,150,"nominal",True,"locate"),
        "dev_mixed":(158000,2400,"nominal",False,"mixed")}
CONDITIONS = ("standard","shift","ray","fan","fan_near","physics","physics_strong","locate","combined")
# Confirmatory sets. Each condition has its own calibration (100 scenes) and test (150 scenes).
SETS["final_train"] = (161000,3000,"nominal",True,"mixed")
for i,c in enumerate(CONDITIONS):
    domain = "shift" if c=="shift" else "nominal"
    SETS["cal_"+c] = (170000+1000*i,100,domain,True,c)
    SETS["test_"+c] = (180000+1000*i,150,domain,True,c)
# Nuisance settings. Out-of-range settings lie outside the training randomisation.
STRONG = dict(spectrum=(np.array([.35,.40,.25]),np.array([2.0,1.0,.55])),scatter=.12,crosstalk=1.2)
FIXED = dict(spectrum=(np.array([.25,.45,.30]),np.array([1.45,1.,.72])),scatter=.04,crosstalk=.6)
CONDITION = {"standard":{},"shift":{},"ray":dict(project="ray"),"fan":dict(project="fan",source=320),
             "fan_near":dict(project="fan",source=200),"physics":dict(project="ray",physics=FIXED),
             "physics_strong":dict(project="ray",physics=STRONG),"locate":dict(jitter=.5),
             "combined":dict(project="fan",source=320,physics=FIXED,jitter=.5)}
RETRY = 100000
MODES = ("local","flank")
FAMILIES = ("varied_a","varied_b","stepped","beaded")
NAMES = ("open","bridge","central","flank","shaved")+tuple(f"{f}_{m}" for f in FAMILIES for m in MODES)
POS = np.isin(np.arange(len(NAMES)),[1,4])
TRAIN = np.arange(9)                 # five controls and both varied families
HELD = np.arange(9,13)               # stepped and beaded shapes never enter training
CUTS = np.r_[2,5:13]                 # interruption cases scored against the ideal observer
T = np.arange(-20,20.01,.5)          # detector offsets around the projected midpoint


def varied(u,v,gap,rng):
    """Random slit: offset, tilt, curvature, width and optional second cut."""
    amp = .3*gap
    o,k = rng.uniform(-.3,.3)*gap,rng.uniform(-.6,.6)
    a,f,ph = rng.uniform(0,.25)*gap,rng.uniform(1,3),rng.uniform(0,2*np.pi)
    h = rng.uniform(.1875,.5)
    centre = o+np.clip(k*v,-amp,amp)+a*np.sin(f*v+ph)
    slit = abs(u-centre)<h
    if rng.random()<.3:
        slit |= abs(u-centre-rng.choice([-1,1])*rng.uniform(.25,.4)*gap)<h
    return slit


def stepped(u,v,gap,w,rng):
    """Staircase crack: two offset vertical runs joined by a short horizontal run."""
    a,b = rng.uniform(.1,.25,2)*gap*np.array([-1,1])*rng.choice([-1,1])
    v0 = rng.uniform(-.3,.3)*max(w,1)
    h = .375
    run = np.where(v<v0,abs(u-a)<h,abs(u-b)<h)
    return run|((abs(v-v0)<h)&(u>=min(a,b)-h)&(u<=max(a,b)+h))


def beaded(u,v,gap,rng):
    """Chain of overlapping round voids threaded on a hairline, like aligned porosity."""
    r = rng.uniform(.3,.42)*min(gap,2.5)
    o = rng.uniform(-.15,.15)*gap
    step = rng.uniform(1.1,1.6)*r
    centres = rng.uniform(0,step)+np.arange(-30,31)*step
    beads = np.zeros(u.shape,bool)
    for c in centres:
        beads |= (u-o)**2+(v-c)**2<r*r
    return beads|(abs(u-o)<.1875)


def interruptions(g,key):
    """Mass-matched severed variants. Raises ValueError when no valid geometry is found."""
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
    rng = np.random.default_rng([150901,key])
    draw = {"varied_a":lambda:varied(u,v,gap,rng),"varied_b":lambda:varied(u,v,gap,rng),
            "stepped":lambda:stepped(u,v,gap,w,rng),"beaded":lambda:beaded(u,v,gap,rng)}
    result,lost = list(originals),[]
    for family in FAMILIES:
        # Redraw shape parameters only for geometric validity; outcomes are never consulted.
        for _ in range(40):
            slit = draw[family]()
            broken = bridge&~slit
            if not np.any(body&slit) and not connected(broken,seeds,True):
                break
        else:
            raise ValueError("No valid "+family)
        count = int(bridge.sum()-broken.sum())
        lost.append(count/GRID**2)
        for mode in MODES:
            if mode=="local":
                zone,priority = (abs(u)<gap/2+6)&(abs(v)<10),u*u+v*v
            else:
                zone,priority = (abs(v)>=6)&(abs(v)<12)&(abs(u)<gap/2+12),field
            mask = change(broken,zone&~slit,priority,count,True)
            if connected(mask,seeds,True) or mask.sum()!=bridge.sum() or np.any(mask&slit):
                raise ValueError("Invalid control")
            im = originals[1].copy()
            im[36:92,36:92] += (mask.astype(float)-bridge).reshape(56,GRID,56,GRID).mean((1,3))
            if im.sum(dtype=float)!=mass[1] or im.min()<0 or im.max()>1:
                raise ValueError("Raster attenuation mismatch")
            result.append(im)
    return np.stack(result),lost


def scene(name,n):
    first,_,domain = SETS[name][:3]
    design = 40*(n//30)+10+n%30   # gap bands above 1.5 px only
    for attempt in range(6):
        key = first+n+RETRY*attempt
        try:
            g = geometry(domain,design,key)
            return key,g,*interruptions(g,key)
        except ValueError as error:
            print("replace",name,first+n,attempt,error,flush=True)
    raise ValueError("No valid geometry")


def canonical(centers):
    """View order and detector sign that put every scene in the joint-axis frame."""
    c0,c1 = np.asarray(centers,float)
    mid = (c0+c1)/2-63.5
    alpha = np.rad2deg(np.arctan2(*(c1-c0)))       # atan2(dy, dx)
    rel = (ANGLES-alpha)%360
    sign = np.where(rel>=180,-1.,1.)
    rel = rel%180
    order = np.argsort(rel)
    th = np.deg2rad(ANGLES)
    t0 = mid[1]*np.cos(th)+mid[0]*np.sin(th)+63.5
    return order,sign,t0,rel


def window(line,centers):
    """Line integrals sampled around the projected midpoint, views in canonical order."""
    order,sign,t0,rel = canonical(centers)
    bins = np.arange(line.shape[0])
    out = np.stack([np.interp(t0[k]+sign[k]*T,bins,line[:,k],left=0,right=0) for k in range(line.shape[1])])
    return out[order].astype("f"),rel[order].astype("f")


def simulate(job):
    name,n = job
    key,g,images,lost = scene(name,n)
    blur = float(g["blur"])
    condition = (SETS[name]+("standard",))[4]
    spec = dict(CONDITION.get(condition,{}))
    legacy = {"fan":dict(project="fan",source=320),"physics":dict(project="ray",physics=FIXED),
              "locate":dict(project="ray",jitter=.5),"ray":dict(project="ray")}
    if name.startswith("dev_") and condition in legacy:
        spec = legacy[condition]
    if condition=="mixed":
        # Domain randomisation for training only: projector, source distance, physics and centres.
        from src import projectors
        r = np.random.default_rng([150904,key])
        kind = r.choice(["study","ray","fan"])
        extra = projectors.random_physics(r) if r.random()<.5 else None
        jitter = r.uniform(0,.7)
        spec = dict(project=None if kind=="study" else kind,source=r.uniform(250,800),
                    physics=extra,jitter=jitter)
    jitter = spec.get("jitter",0.)
    if spec.get("project") is None and spec.get("physics") is None:
        mus = [gaussian_filter1d(np.exp(-SCALE*radon(im,ANGLES)),blur,axis=0) for im in images]
    else:
        from src import projectors
        def project(im):
            if spec.get("project")=="fan":
                return projectors.fan(im,ANGLES,spec["source"],2*spec["source"])
            return projectors.parallel(im,ANGLES) if spec.get("project")=="ray" else radon(im,ANGLES)
        extra = spec.get("physics")
        mus = [projectors.expected(project(im),SCALE,blur,physics=extra is not None,**(extra or {}))
               for im in images]
    # Localisation stress: the classifier receives centres with 0.5 px standard error per axis.
    centers = g["centers_yx"]
    if jitter:
        centers = centers+np.random.default_rng([150903,key]).normal(0,jitter,(2,2))
    scans,counts,windows,llr = [],[],[],[]
    for flux in (2000,20000):
        raws = []
        for j,mu in enumerate(mus):
            raw = np.random.default_rng([150902,key,flux,j]).poisson(mu*flux).astype("int32")
            line = -np.log(np.maximum(raw,1)/flux)/SCALE
            scans.append(backproject(line.astype("f"),ANGLES))
            windows.append(window(line,centers)[0])
            counts.append(raw)
            raws.append(raw)
        # Exact signal-known-exactly log likelihood ratio, bridge versus each interruption.
        b = mus[1]*flux
        pair = []
        for c in CUTS:
            m = mus[c]*flux
            lr = np.log(b/m)
            pair.append([(raws[1]*lr-(b-m)).sum(),(raws[c]*lr-(b-m)).sum()])
        llr.append(pair)
    rel = window(np.zeros((128,len(ANGLES))),centers)[1]
    meta = [g["gap_px"],g["neck_px"],key,*lost]
    return np.stack(scans).astype("f"),np.stack(counts),blur,centers,np.stack(windows),rel,np.array(llr),meta


def extract(job):
    images,counts,blur,k = job
    return [features(im,raw,(2000,20000)[i//k],blur) for i,(im,raw) in enumerate(zip(images,counts))]


def main(name):
    import torch
    first,size,_,neck = SETS[name][:4]
    OUT.mkdir(exist_ok=True)
    path = OUT/f"{name}.npz"
    if path.exists():
        raise FileExistsError(path)
    net = network()
    P,W,R,L,F,M = [],[],[],[],[],[]
    with ProcessPoolExecutor(4) as pool,torch.inference_mode():
        for start in range(0,size,20):
            jobs = []
            for fbp,counts,blur,centers,win,rel,llr,meta in pool.map(
                    simulate,[(name,n) for n in range(start,min(start+20,size))]):
                im = net(torch.from_numpy(fbp[:,None])).numpy()[:,0]
                P.append([[patch(a,centers),patch(b,centers)] for a,b in zip(fbp,im)])
                W.append(win)
                R.append(rel)
                L.append(llr)
                M.append(meta)
                jobs.append((im,counts,blur,len(fbp)//2))
            if neck:
                F.extend(pool.map(extract,jobs))
            print(name,len(P),flush=True)
    k = len(NAMES)
    extra = dict(neck=np.array(F).reshape(size,2,k,47)) if neck else {}
    np.savez(path,patches=np.array(P,dtype="f").reshape(size,2,k,2,len(V),len(U)),
             windows=np.array(W,dtype="f").reshape(size,2,k,len(ANGLES),len(T)),
             rel=np.array(R,dtype="f"),llr=np.array(L),meta=np.array(M),
             keys=np.arange(first,first+size),**extra)


if __name__=="__main__":
    main(sys.argv[1])
