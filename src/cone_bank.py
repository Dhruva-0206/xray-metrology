"""3D cone-beam check: matched bridge and interruption volumes, 15 cone-beam views, an exact
ideal observer and reconstructed patches for a 3D classifier.

python -m src.cone_bank <set>
"""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import ndimage

from src.material_bank import BASE

OUT = BASE/"outputs/cone_v1"
# name: (first key, scenes, domain). Domains set the joint height above the orbit plane.
SETS = {"dev_train":(200000,600,"mixed"),"dev_mid":(200700,100,"mid"),"dev_off":(200800,100,"off"),
        # Confirmatory sets (docs/cone_protocol.md); test sets are generated only after the lock.
        "train":(201000,1200,"mixed"),"cal":(202500,300,"mixed"),
        "test_mid":(203000,300,"mid"),"test_off":(203500,300,"off")}
RETRY = 100000
N = 64                                  # volume edge in voxels
C = (N-1)/2                             # rotation centre
S = 3                                   # supersampling per axis
BOX = np.array([48,48,32])              # local box (x, y, z) holding the joint pair
VIEWS = 15
BETA = 2*np.pi*np.arange(VIEWS)/VIEWS   # full circular orbit
D = 100.                                # source to rotation centre
DET = 72                                # virtual detector at the rotation centre, 1-voxel bins
SCALE = .04                             # attenuation per voxel of solder
FLUX = (2000,20000)
NAMES = ("open","bridge","shaved","central","varied_a","varied_b","stepped","beaded")
POS = np.isin(np.arange(len(NAMES)),[1,2])
TRAIN = np.arange(6)                    # controls, central cut and both varied families
HELD = np.arange(6,8)                   # staircase cracks and void chains never enter training
CUTS = np.arange(3,8)                   # interruptions scored against the ideal observer
PU,PV,PN = np.arange(-20,20.01,.5),np.arange(-8,8.01,.5),np.arange(-6,6.01,1.)


def geometry(domain,key):
    rng = np.random.default_rng([200900,key])
    g = dict(rx=rng.uniform(6,9,2),ry=rng.uniform(6,9,2),rz=rng.uniform(4,6,2),exponent=rng.uniform(2,3),
             gap=rng.uniform(2,5),width=rng.uniform(1,3),thick=rng.uniform(1,3),
             theta=rng.uniform(0,np.pi),tilt=np.deg2rad(rng.uniform(-15,15)))
    if domain=="mixed":
        domain = rng.choice(["mid","off"])
    z = rng.uniform(-2,2) if domain=="mid" else rng.choice([-1,1])*rng.uniform(10,14)
    g["domain"] = domain
    g["mid"] = np.array([C+rng.uniform(-3,3),C+rng.uniform(-3,3),C+z])
    return g


def frame(theta,tilt):
    a = np.array([np.cos(theta)*np.cos(tilt),np.sin(theta)*np.cos(tilt),np.sin(tilt)])
    b = np.array([-np.sin(theta),np.cos(theta),0.])
    return a,b,np.cross(a,b)


def centres(g):
    a,_,_ = frame(g["theta"],g["tilt"])
    off = np.array([-(g["gap"]/2+g["rx"][0]),g["gap"]/2+g["rx"][1]])
    return g["mid"][None]+off[:,None]*a[None]


def change(material,zone,priority,count):
    """Add `count` voxels from zone, lowest priority first."""
    idx = np.flatnonzero((zone&~material).ravel())
    if len(idx)<count:
        raise ValueError("Not enough room to relocate material")
    pick = idx[np.argsort(priority.ravel()[idx],kind="stable")[:count]]
    out = material.copy().ravel()
    out[pick] = True
    return out.reshape(material.shape)


def connected(mask,seeds):
    lab,_ = ndimage.label(mask,structure=np.ones((3,3,3)))
    a,b = (lab[tuple(s)] for s in seeds)
    return a>0 and a==b


def slit(kind,u,v,n,gap,rng):
    h = rng.uniform(.1875,.5)
    if kind=="central":
        return abs(u)<h
    if kind=="varied":
        amp = .3*gap
        o,k1,k2 = rng.uniform(-.3,.3)*gap,rng.uniform(-.6,.6),rng.uniform(-.6,.6)
        a,f,ph = rng.uniform(0,.25)*gap,rng.uniform(1,3),rng.uniform(0,2*np.pi)
        centre = o+np.clip(k1*v+k2*n,-amp,amp)+a*np.sin(f*(v if rng.random()<.5 else n)+ph)
        cut = abs(u-centre)<h
        if rng.random()<.3:
            cut |= abs(u-centre-rng.choice([-1,1])*rng.uniform(.25,.4)*gap)<h
        return cut
    if kind=="stepped":
        a,b = rng.uniform(.1,.25,2)*gap*np.array([-1,1])*rng.choice([-1,1])
        along = v if rng.random()<.5 else n
        t0 = rng.uniform(-.3,.3)
        run = np.where(along<t0,abs(u-a)<.375,abs(u-b)<.375)
        return run|((abs(along-t0)<.375)&(u>=min(a,b)-.375)&(u<=max(a,b)+.375))
    # beaded: a sheet of overlapping spherical voids threaded on a hairline plane
    r = rng.uniform(.3,.42)*min(gap,2.5)
    o = rng.uniform(-.15,.15)*gap
    step = rng.uniform(1.1,1.6)*r
    cv,cn = rng.uniform(0,step,2)
    dv = (v-cv+step/2)%step-step/2
    dn = (n-cn+step/2)%step-step/2
    return ((u-o)**2+dv**2+dn**2<r*r)|(abs(u-o)<.1875)


def volumes(g,key):
    """Eight matched volumes (64^3) and the joint centres. Raises ValueError for invalid geometry."""
    lo = np.round(g["mid"]-BOX/2).astype(int)
    if np.any(lo<0) or np.any(lo+BOX>N):
        raise ValueError("Joint pair outside the volume")
    axes = [(lo[i]-.5+(np.arange(BOX[i]*S)+.5)/S).astype("f") for i in range(3)]
    X,Y,Z = np.meshgrid(*axes,indexing="ij")
    a,b,c = frame(g["theta"],g["tilt"])
    dx,dy,dz = X-np.float32(g["mid"][0]),Y-np.float32(g["mid"][1]),Z-np.float32(g["mid"][2])
    del X,Y,Z
    u = dx*a[0]+dy*a[1]+dz*a[2]
    v = dx*b[0]+dy*b[1]
    n = dx*c[0]+dy*c[1]+dz*c[2]
    gap,e = g["gap"],g["exponent"]
    cx = [-g["rx"][0]-gap/2,g["rx"][1]+gap/2]
    field = np.minimum(*[abs((u-cx[j])/g["rx"][j])**e+abs(v/g["ry"][j])**e+abs(n/g["rz"][j])**e for j in (0,1)])
    body = field<=1
    bar = (abs(u)<=gap/2+2)&(abs(v)<=g["width"]/2)&(abs(n)<=g["thick"]/2)
    bridge = body|bar
    seeds = [np.round((p-lo+.5)*S-.5).astype(int) for p in centres(g)]
    if not all(body[tuple(s)] for s in seeds) or not connected(bridge,seeds):
        raise ValueError("Invalid bridge")
    total = int(bridge.sum())
    local = (abs(u)<gap/2+4)&(abs(v)<6)&(abs(n)<6)
    flank = (abs(v)>=6)&(abs(v)<12)&(abs(u)<gap/2+12)&(abs(n)<6)
    rng = np.random.default_rng([200901,key])
    out = []
    for name in NAMES:
        if name=="bridge":
            mask = bridge
        elif name=="open":
            mask = change(body,flank,field,total-int(body.sum()))
        elif name=="shaved":
            s = rng.uniform(.45,.7)
            thin = body|((abs(u)<=gap/2+2)&(abs(v)<=s*g["width"]/2)&(abs(n)<=s*g["thick"]/2))
            mask = change(thin,flank,field,total-int(thin.sum()))
        else:
            kind = name.split("_")[0]
            # Redraw shape parameters only for geometric validity; outcomes are never consulted.
            for _ in range(40):
                cut = slit(kind,u,v,n,gap,rng)
                broken = bridge&~cut
                if not np.any(body&cut) and np.any(bar&cut) and not connected(broken,seeds):
                    break
            else:
                raise ValueError("No valid "+name)
            mask = change(broken,local&~cut,v*v+n*n+.01*u*u,total-int(broken.sum()))
        if mask.sum()!=total or connected(mask,seeds)!=(name in ("bridge","shaved")):
            raise ValueError("Invalid "+name)
        vol = np.zeros((N,N,N),"f")
        vol[lo[0]:lo[0]+BOX[0],lo[1]:lo[1]+BOX[1],lo[2]:lo[2]+BOX[2]] = mask.reshape(
            BOX[0],S,BOX[1],S,BOX[2],S).mean((1,3,5))
        out.append(vol)
    return np.stack(out)                 # variant, x, y, z


def detector():
    t = np.arange(DET)-(DET-1)/2
    return np.meshgrid(t,t,indexing="ij")        # t (in-plane), z


def project(vols):
    """Line integrals (variant, view, t, z) along cone-beam rays, trilinear samples every 0.5 voxel."""
    import torch
    import torch.nn.functional as F
    t,z = detector()
    lam = np.arange(D-46,D+46.01,.5)
    out = []
    vt = torch.from_numpy(np.ascontiguousarray(vols.transpose(0,3,2,1)))[:,None]   # variant, 1, z, y, x
    for beta in BETA:
        s = np.array([C+D*np.cos(beta),C+D*np.sin(beta),C])
        et = np.array([-np.sin(beta),np.cos(beta),0.])
        d = np.array([C,C,C])[None,None]+t[...,None]*et+z[...,None]*np.array([0,0,1.])
        ray = d-s
        ray /= np.linalg.norm(ray,axis=-1,keepdims=True)
        p = s+lam[:,None,None,None]*ray[None]                  # sample, t, z, xyz
        grid = torch.from_numpy((p/(N-1)*2-1).astype("f"))[None].expand(len(vols),-1,-1,-1,-1)
        val = F.grid_sample(vt,grid,mode="bilinear",padding_mode="zeros",align_corners=True)
        out.append(val[:,0].sum(1).numpy()*.5)
    return np.stack(out,1)


def expected(line,flux,blur=.5):
    trans = ndimage.gaussian_filter(np.exp(-SCALE*line),(0,0,blur,blur),mode="nearest")
    return flux*np.maximum(trans,1e-12)


def ramp(n=2*DET):
    """Ram-Lak kernel for unit detector spacing."""
    k = np.arange(-n,n+1)
    h = np.zeros(len(k))
    h[n] = .25
    odd = k%2==1
    h[odd] = -1/(np.pi*k[odd])**2
    return h


def fdk(counts,flux,points):
    """FDK estimate at world points (..., 3) from counts (view, t, z)."""
    import torch
    import torch.nn.functional as F
    t,z = detector()
    p = -np.log(np.maximum(counts,1)/flux)/SCALE
    p = p*D/np.sqrt(D*D+t*t+z*z)
    h = ramp()
    m = len(h)//2
    q = np.apply_along_axis(lambda r: np.convolve(r,h)[m:m+DET],1,p)            # filter along t
    pts = points.reshape(-1,3)-C
    acc = np.zeros(len(pts))
    qt = torch.from_numpy(q.astype("f"))[:,None]                              # view, 1, t, z
    for j,beta in enumerate(BETA):
        es = np.array([np.cos(beta),np.sin(beta),0.])
        et = np.array([-np.sin(beta),np.cos(beta),0.])
        U = D-pts@es
        tt,zz = D*(pts@et)/U,D*pts[:,2]/U
        grid = np.stack([zz/((DET-1)/2),tt/((DET-1)/2)],-1).astype("f")       # x->z, y->t
        val = F.grid_sample(qt[j:j+1],torch.from_numpy(grid)[None,None],mode="bilinear",
                            padding_mode="zeros",align_corners=True)[0,0,0].numpy()
        acc += (D/U)**2*val
    return (acc*np.pi/VIEWS).reshape(points.shape[:-1])


def patch_points(g):
    """Canonical patch between the two known joint centres: (n, v, u, xyz)."""
    c1,c2 = centres(g)
    a = (c2-c1)/np.linalg.norm(c2-c1)
    b = np.cross([0,0,1.],a)
    b /= np.linalg.norm(b)
    c = np.cross(a,b)
    mid = (c1+c2)/2
    return mid+PN[:,None,None,None]*c+PV[None,:,None,None]*b+PU[None,None,:,None]*a


def simulate(item):
    name,n = item
    import torch
    torch.set_num_threads(1)
    first,_,domain = SETS[name]
    for attempt in range(6):
        key = first+n+RETRY*attempt
        g = geometry(domain,key)
        try:
            vols = volumes(g,key)
            break
        except ValueError as error:
            print("replace",name,key,attempt,error,flush=True)
    else:
        raise RuntimeError(f"No valid scene for {name} {n}")
    line = project(vols)
    pts = patch_points(g)
    patches = np.zeros((2,len(NAMES))+pts.shape[:-1],"f")
    llr = np.zeros((2,len(CUTS),2))
    for f,flux in enumerate(FLUX):
        lam = expected(line,flux)
        counts = np.stack([np.random.default_rng([200902,key,f,j]).poisson(lam[j]) for j in range(len(NAMES))])
        for j in range(len(NAMES)):
            patches[f,j] = fdk(counts[j],flux,pts)
        for i,j in enumerate(CUTS):
            w = np.log(lam[1]/lam[j])
            off = (lam[1]-lam[j]).sum()
            llr[f,i] = [(counts[1]*w).sum()-off,(counts[j]*w).sum()-off]
    meta = [g["gap"],g["width"],g["thick"],g["mid"][2]-C,np.rad2deg(g["tilt"]),float(g["domain"]=="off")]
    return key,patches.astype(np.float16),llr,np.array(meta)


def main(name):
    OUT.mkdir(parents=True,exist_ok=True)
    size = SETS[name][1]
    with ProcessPoolExecutor(6) as pool:            # about 0.5 GB per worker
        res = list(pool.map(simulate,[(name,n) for n in range(size)],chunksize=4))
    keys,patches,llr,meta = map(np.stack,zip(*res))
    np.savez(OUT/f"{name}.npz",keys=keys,patches=patches,llr=llr,meta=meta)
    print(name,len(keys),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
