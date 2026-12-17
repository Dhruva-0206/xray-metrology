"""Paired acquisition arms for the improved connectivity classifier.

Every scene and interruption is shared across arms. Each arm sees its own Poisson draws.
python -m src.angle_bank <set>
"""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from src.connect_bank import U, V, patch
from src.material_bank import ANGLES, BASE, SCALE, backproject, gaussian_filter1d, geometry, network, radon
from src.varied_bank import CUTS, NAMES, RETRY, TRAIN, interruptions

OUT = BASE/"outputs/angle_v1"
SETS = {"train":(190000,1500,"nominal"),
        "cal_nominal":(192000,150,"nominal"),"cal_shift":(193000,150,"shift"),
        "test_nominal":(194000,200,"nominal"),"test_shift":(195000,200,"shift")}
ARMS = ("base15","uniform20","targeted20","repeat20")
OFFSETS = np.array([-12.,-6.,0.,6.,12.])   # degrees from the joint axis, fixed in advance


def angles(arm,axis):
    """Projection angles for an arm. axis is the joint-axis direction in degrees."""
    if arm=="base15":
        return ANGLES
    if arm=="uniform20":
        return np.arange(20)*9.
    if arm=="targeted20":
        return np.r_[ANGLES,(axis+OFFSETS)%180]
    nearest = ANGLES[np.argmin(abs((ANGLES-axis+90)%180-90))]
    return np.r_[ANGLES,np.full(5,nearest)]


def scene(name,n):
    first,_,domain = SETS[name]
    design = 40*(n//30)+10+n%30
    for attempt in range(6):
        key = first+n+RETRY*attempt
        try:
            g = geometry(domain,design,key)
            return key,g,*interruptions(g,key)
        except ValueError as error:
            print("replace",name,first+n,attempt,error,flush=True)
    raise ValueError("No valid geometry")


def simulate(job):
    name,n = job
    key,g,images,lost = scene(name,n)
    blur = float(g["blur"])
    c0,c1 = np.asarray(g["centers_yx"],float)
    axis = float(np.rad2deg(np.arctan2(*(c1-c0))))%180
    scans,llr = [],[]
    for a,arm in enumerate(ARMS):
        theta = angles(arm,axis)
        mus = [gaussian_filter1d(np.exp(-SCALE*radon(im,theta)),blur,axis=0) for im in images]
        pairs = []
        for flux in (2000,20000):
            raws = []
            for j,mu in enumerate(mus):
                raw = np.random.default_rng([190902,key,a,flux,j]).poisson(mu*flux)
                line = -np.log(np.maximum(raw,1)/flux)/SCALE
                scans.append(backproject(line.astype("f"),theta))
                raws.append(raw)
            b = mus[1]*flux
            pair = []
            for c in CUTS:
                m = mus[c]*flux
                lr = np.log(b/m)
                pair.append([(raws[1]*lr-(b-m)).sum(),(raws[c]*lr-(b-m)).sum()])
            pairs.append(pair)
        llr.append(pairs)
    return np.stack(scans).astype("f"),g["centers_yx"],np.array(llr),[g["gap_px"],g["neck_px"],key,axis,*lost]


def main(name):
    import torch
    first,size,_ = SETS[name]
    OUT.mkdir(exist_ok=True)
    path = OUT/f"{name}.npz"
    if path.exists():
        raise FileExistsError(path)
    net = network()
    P,L,M = [],[],[]
    with ProcessPoolExecutor(4) as pool,torch.inference_mode():
        for start in range(0,size,20):
            for fbp,centers,llr,meta in pool.map(simulate,[(name,n) for n in range(start,min(start+20,size))]):
                im = net(torch.from_numpy(fbp[:,None])).numpy()[:,0]
                x = np.array([[patch(a,centers),patch(b,centers)] for a,b in zip(fbp,im)],dtype=np.float16)
                x = x.reshape(len(ARMS),2,len(NAMES),2,len(V),len(U))
                P.append(x[:,:,TRAIN] if name=="train" else x)
                L.append(llr)
                M.append(meta)
            print(name,len(P),flush=True)
    # Training banks keep only the training variants.
    np.savez(path,patches=np.stack(P),
             llr=np.array(L),meta=np.array(M),keys=np.arange(first,first+size))


if __name__=="__main__":
    main(sys.argv[1])
