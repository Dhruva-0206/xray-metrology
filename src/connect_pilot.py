"""Development pilot: where is bridge-versus-cut information in the projections?

Privileged diagnostic with known noise-free alternatives on fresh development keys.
No detector is scored. Run python -m src.connect_pilot.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.ndimage import gaussian_filter1d

from src.adaptive import VISIBLE
from src.material_bank import BASE, SCALE, controls, geometry, radon
from src.one_view import THETA
from src.sensitivity_diagnosis import save

OUT = BASE/"outputs/connect_pilot"
GROUPS = {"nominal":(130000,80),"shift":(131000,80)}


def per_angle(job):
    group,n,key = job
    g = geometry(group,n,key)
    im = controls(g)[0]
    rows = []
    mu = [gaussian_filter1d(np.exp(-SCALE*radon(a,THETA)),g["blur"],axis=0).astype(float) for a in im[[1,2]]]
    for flux in (2000,20000):
        b = .5*np.square(np.sqrt(mu[0]*flux)-np.sqrt(mu[1]*flux)).sum(0)  # per-angle exponent
        hidden = np.setdiff1d(np.arange(120),VISIBLE)
        ranked = hidden[np.argsort(-b[hidden])]
        scout = b[VISIBLE].sum()
        rows.append(dict(group=group,key=key,flux=flux,width=float(g["neck_px"]),gap=float(g["gap_px"]),
                         axis=float(g["angle_deg"]),best=int(ranked[0]),
                         err15=.5*np.exp(-scout),err16=.5*np.exp(-scout-b[ranked[0]]),
                         err25=.5*np.exp(-scout-b[ranked[:10]].sum()),
                         err25rep=.5*np.exp(-scout*25/15),err120=.5*np.exp(-b.sum()),
                         share_top=float(b[ranked[0]]/b.mean())))
    return rows


def main():
    OUT.mkdir(exist_ok=False)
    rows = []
    with ProcessPoolExecutor(4) as pool:
        for group,(first,n) in GROUPS.items():
            for r in pool.map(per_angle,[(group,i,first+i) for i in range(n)]):
                rows.extend(r)
    save(OUT/"angles.csv",rows)
    for group in GROUPS:
        for flux in (2000,20000):
            sel = [r for r in rows if r["group"]==group and r["flux"]==flux]
            print(group,flux,{k:round(float(np.mean([r[k] for r in sel])),4)
                              for k in ("err15","err16","err25","err25rep","err120","share_top")})
    # Does the best added angle track the joint axis?
    offset = np.array([(THETA[r["best"]]-r["axis"])%180 for r in rows])
    print("best-angle minus axis, deciles",np.percentile(offset,np.arange(0,101,10)).round(1))


if __name__=="__main__":
    main()
