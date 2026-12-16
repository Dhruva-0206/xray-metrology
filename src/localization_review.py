"""Recompute review capacity within each bootstrap draw and compare decisions."""
import csv
import numpy as np
from src.localization_score import OUT, save, select


def reviews(p,y,keys):
    call = p>=.5
    d = select(p,call,np.zeros_like(call),keys,32)
    assert (d.sum(-1)==32).all()
    m = (~call & y & ~d).sum(-1)
    a = (call & ~y & ~d).sum(-1)
    return np.stack((m,a,5*m+a),axis=-1)


def main():
    with (OUT/"summary.csv").open() as f:
        summary = {r["variant"]:r for r in csv.DictReader(f) if r["mode"]=="selected"}
    names = list(summary)
    with np.load(OUT/"predictions.npz") as z:
        truth = z["truth"]
        p = np.stack([z[n+"_selected"] for n in names])
        fixed = np.stack([z[n+"_fixed"] for n in names])
    assert names[0]=="reference"
    keys = np.random.default_rng(31704).permutation(len(truth))
    base = reviews(p,truth,keys)
    rng = np.random.default_rng(31705)
    samples = []
    for _ in range(100):
        i = (4*rng.integers(80,size=(50,80,1))+np.arange(4)).reshape(50,320)
        counts = reviews(p[:,i],truth[i],keys[i])
        samples.append(counts-counts[:1])
    lo,hi = np.percentile(np.concatenate(samples,axis=1),[2.5,97.5],axis=1)
    rows = []
    for j,n in enumerate(names):
        nr = int(((p[j]>=.5)!=(fixed[j]>=.5)).sum())
        assert nr<=int(summary[n]["angle_changes"])
        for k,key in enumerate(("auto_misses","auto_alarms","loss")):
            assert base[j,k]==int(summary[n][key])
            rows.append(dict(variant=n,metric=key,delta=base[j,k]-base[0,k],low=lo[j,k],
                             high=hi[j,k],reselection_call_flips=nr))
    save("reranked.csv",rows)


if __name__=="__main__":
    main()
