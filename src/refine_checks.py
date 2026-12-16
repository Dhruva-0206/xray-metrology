"""Conditional paired intervals and bidirectional registration checks."""
import csv
import numpy as np
from src.refine import OUT, ARMS, save
from src.fics_register import REGIONS, register, OUT as FICS


def paired(delta):
    # Outcomes already held out. No refitting in this conditional audit.
    rng = np.random.default_rng(26413)
    draws = []
    for _ in range(50):
        s = rng.integers(5,size=(100,5,1))
        i = rng.integers(40,size=(100,1,40))
        draws.append(delta[s,i].sum(2).mean(1))
    return np.percentile(np.concatenate(draws),[2.5,97.5],axis=0)


def main():
    results = []
    for arm in ARMS:
        with np.load(OUT/f"{arm}.npz") as z:
            meta = z["meta"]
            assert (meta[:,0].reshape(40,16)==meta[::16,0,None]).all()
            y = meta[:,4].astype(bool)
            def errors(method):
                calls = np.stack([z[f"{method}_{k}"][1].astype(bool) for k in range(5)])
                return np.stack((~calls & y,calls & ~y),-1).reshape(5,40,16,2).sum(2)
            for method in ("fixed","image","counts","cnn"):
                diff = errors("fusion")-errors(method)
                lo,hi = paired(diff)
                for j,label in enumerate(("misses","alarms")):
                    results.append(dict(arm=arm,vs=method,metric=label,
                                        delta=diff[:,:,j].sum(1).mean(),lo=lo[j],hi=hi[j]))
    save("paired.csv",results)
    stack = np.load(FICS/"frontal.npy",mmap_mode="r")
    path = FICS/"registered/profiles.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    checks = []
    for row in rows:
        k = int(row["slice"])-535
        if k == 5 or not int(row["accepted"]):
            continue
        l,r,y = REGIONS[int(row["region"])-1]
        dx,dy = int(row["dx"]),int(row["dy"])
        u,v,ncc = register(stack[k],stack[5],(l+r)//2+dx,y+dy)
        checks.append(dict(region=row["region"],slice=row["slice"],reverse_corr=ncc,
                           residual=max(abs(dx+u),abs(dy+v)),moved=int(bool(dx or dy))))
    save("roundtrip.csv",checks)
    print("Nonreference accepted",len(checks),"moved",sum(r["moved"] for r in checks),
          "exact",sum(r["residual"]==0 for r in checks),"within one",
          sum(r["residual"]<=1 for r in checks))


if __name__ == "__main__":
    main()
