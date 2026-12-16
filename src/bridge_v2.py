"""Matched 2D CT bridge benchmark. Run python -m src.bridge_v2."""
import csv
import hashlib
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy
from scipy.ndimage import gaussian_filter1d, label
from src.pilot import radon, backproject

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE/"data/synthetic_v2"
SEED = 26401
SPLITS = dict(train=200, validation=40, calibration=40, test=40, shift=40)
VIEWS = (15, 30, 60, 120)
FLUX = (2000, 20000)
THETA = np.arange(120)*1.5
SCALE = .04
WIDTHS = (.5, 1., 2., 3., 5.)
GRID = 8


def connected(mask, centers, diagonal=False):
    regions, _ = label(mask, structure=np.ones((3,3)) if diagonal else None)
    a, b = regions[tuple(np.rint(centers).astype(int).T)]
    if not a or not b:
        raise ValueError("Center outside segmented joint")
    return bool(a == b)


def layout():
    ids = np.random.default_rng(SEED).permutation(sum(SPLITS.values()))
    start = 0
    for split, count in SPLITS.items():
        for n, key in enumerate(ids[start:start+count]):
            yield split, n, int(key)
        start += count


def geometry(split, n, key):
    rng = np.random.default_rng([SEED,key])
    shifted = split == "shift"
    # Sweep neck thickness and blur in each split. Randomize the open gap
    # independently within strata, including a continuous interval around six.
    width = WIDTHS[n%5]
    blur = (.35, .95)[(n//5)%2]
    lo, hi = ((.35,1.5),(1.5,4.),(4.,5.5),(5.5,6.5))[(n//10)%4]
    gap = rng.uniform(lo, hi)
    rx, ry = rng.uniform(12,17,(2,2))
    angle = rng.uniform(-18,18) if not shifted else rng.choice([-1,1])*rng.uniform(27,45)
    c,s = np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
    x0,y0 = rng.uniform(60,67,2)
    cx = np.array([-rx[0]-gap/2,rx[1]+gap/2])
    centers = np.stack((y0+cx*s,x0+cx*c),axis=1)
    exponent = rng.uniform(1.8,2.6) if not shifted else 3.6
    bend = rng.uniform(-.45,.45)
    taper = rng.uniform(0,.55)
    length = gap/2+3
    contrast = rng.uniform(.65,1.)
    # Continuous minimum separation along the local axis is at v=0.
    # Within the gap the neck has minimum vertical thickness width at u=0.
    def masks(u,v):
        body = (abs((u-cx[0])/rx[0])**exponent + abs(v/ry[0])**exponent <= 1)
        body |= (abs((u-cx[1])/rx[1])**exponent + abs(v/ry[1])**exponent <= 1)
        a = np.clip(u/length,-1,1)
        neck = (abs(u)<=length) & (abs(v-bend*np.sin(np.pi*a))<=width/2*(1+taper*a*a))
        return body, neck

    # Independent connectivity check in local coordinates at 16 samples/pixel.
    u = np.arange(-352,353)[None,:]/16
    v = np.arange(-96,97)[:,None]/16
    body, neck = masks(u,v)
    seeds = np.stack((np.full(2,96),352+cx*16),axis=1)
    assert not connected(body,seeds,True) and connected(body|neck,seeds)
    y,x = np.indices((128,128))
    u0 = (x-x0)*c+(y-y0)*s
    v0 = (y-y0)*c-(x-x0)*s
    clean = np.zeros((2,128,128),np.float32)
    # Evaluate only the bounding box containing both joints.
    region = (abs(u0)<40)&(abs(v0)<20)
    U,V = u0[region],v0[region]
    counts = np.zeros((2,len(U)),np.uint8)
    sub = (np.arange(GRID)+.5)/GRID-.5
    for dy in sub:
        for dx in sub:
            b,t = masks(U+dx*c+dy*s,V+dy*c-dx*s)
            counts[0] += b
            counts[1] += b|t
    clean[:,region] = counts/(GRID*GRID)
    # Two rows of nearby pads and a trace, outside the target region.
    clutter = (abs(v0+42)<1.25)&(abs(u0)<30)
    for sign in (-1,1):
        for loc in (-22,0,22):
            pad = (u0-loc)**2+(v0-sign*31)**2 <= rng.uniform(3,6)**2
            if shifted:
                pad = (abs(u0-loc)<5)&(abs(v0-sign*31)<4)
            clutter |= pad
    clean[:,clutter] = contrast
    order = rng.permutation(2)
    return dict(clean=clean[order], bridge=order, centers_yx=centers, gap_px=gap,
                neck_px=width, blur=blur, angle_deg=angle, exponent=exponent,
                rx=rx, ry=ry, bend=bend, taper=taper, origin_xy=[x0,y0])


def generate(job):
    split,n,key = job
    g = geometry(*job)
    output = ROOT/split/f"{key:04}.npz"
    arrays = dict(**g, key=key, seed=SEED, theta=THETA, scale=SCALE, flux=FLUX, views=VIEWS)
    ideal = np.stack([radon(a, THETA) for a in g["clean"]])
    arrays["ideal"] = ideal
    transmitted = gaussian_filter1d(np.exp(-SCALE*ideal),g["blur"],axis=1)
    for views in VIEWS:
        step = 120//views
        for flux in FLUX:
            rng = np.random.default_rng([SEED,key,views,flux])
            counts = rng.poisson(flux*transmitted[:,:,::step])
            p = (-np.log(np.maximum(counts,1)/flux)/SCALE).astype("f")
            suffix = f"{views}_{flux}"
            arrays["counts_"+suffix] = counts.astype(np.uint32)
            arrays["fbp_"+suffix] = np.stack([backproject(a,THETA[::step]) for a in p]).astype("f")
    tmp = output.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f,**arrays)
    tmp.replace(output)
    return [split,n,key,output.name,hashlib.sha256(output.read_bytes()).hexdigest()]


def main():
    ROOT.mkdir(exist_ok=False)
    for split in SPLITS:
        (ROOT/split).mkdir()
    config = dict(seed=SEED,splits=SPLITS,views=VIEWS,flux=FLUX,scale=SCALE,
                  widths=WIDTHS,grid=GRID,python=platform.python_version(),
                  numpy=np.__version__,scipy=scipy.__version__,
                  code={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (Path(__file__),BASE/"src/pilot.py")})
    (ROOT/"config.json").write_text(json.dumps(config,indent=2))
    start = time.monotonic()
    with (ROOT/"manifest.csv").open("w",newline="") as f, ProcessPoolExecutor(4) as pool:
        w=csv.writer(f)
        w.writerow(["split","index","key","file","sha256"])
        for count,row in enumerate(pool.map(generate,layout()),1):
            w.writerow(row)
            if count%20==0:
                f.flush()
                print(count,row[0],round(time.monotonic()-start,1),"seconds",flush=True)
    print("Completed",count,flush=True)


if __name__=="__main__":
    main()
