"""V2 frozen-vs-retrained matched comparison on development sets only."""
import csv
import json
from pathlib import Path
import numpy as np
from src.threshold_sweep import CUTS, MID, DEST, classify, choose, counts
from src.detectability import METHODS, ROOT, BASE, FLUX, VIEWS

FOLDER=BASE/"outputs/bridge_models/42"


def predictions(split):
    assert split in ("train","validation")
    with np.load(DEST/(split+".npz")) as old:
        meta=old["meta"]
        np.testing.assert_array_equal(old["methods"], METHODS)
        np.testing.assert_array_equal(old["cuts"],CUTS)
        previous=old["calls"][:,0]
    keys=json.loads((FOLDER/"run.json").read_text())[split]
    inputs=[np.load(FOLDER/f"{split}_{name}.npy",mmap_mode="r") for name in METHODS[2:]]
    results=[]
    for i,key in enumerate(keys):
        with np.load(ROOT/split/f"{key:04}.npz") as z:
            centers=z["centers_yx"]
            labels=z["bridge"]
        for j,v in enumerate(VIEWS):
            for k,f in enumerate(FLUX):
                for slot,t in enumerate(labels):
                    assert list(meta[len(results)])==[key,v,f,slot,t]
                    results.append([classify(a[i,j,k,slot],centers,4) for a in inputs])
    assert len(results)==len(meta)
    return meta,np.concatenate([previous,np.array(results)],axis=1)


def compare(y,p,b):
    r=counts(p,y)
    r.update(lost=int(((y==1)&(b==1)&(p==0)).sum()),
             invented=int(((y==0)&(b==0)&(p==1)).sum()),
             recovered=int(((y==1)&(b==0)&(p==1)).sum()),
             cleared=int(((y==0)&(b==1)&(p==0)).sum()))
    return r


def main():
    names=METHODS[:2]+[v+"_"+m for v in ("v1","v2") for m in METHODS[2:]]
    train,a=predictions("train")
    cut=[choose(a[:,i],train[:,-1]) for i in range(len(names))]
    meta,data=predictions("validation")
    assert not set(train[:,0]) & set(meta[:,0])
    y=meta[:,-1]
    assert sum(y==1)==sum(y==0)==320
    np.savez_compressed(FOLDER/"calls.npz",meta=meta,validation=data,train_meta=train,
                        train=a,cutoffs=CUTS,methods=names)
    rows=[]
    rng=np.random.default_rng(26403)
    resamples=rng.integers(0,40,(10000,40))
    for rule,indices in [("fixed",[MID]*len(names)),("selected",cut)]:
        b=data[:,0,indices[0]]
        for i,name in enumerate(names):
            p=data[:,i,indices[i]]
            stats=compare(y,p,b)
            diffs=((p!=y).astype(int)-(b!=y).astype(int)).reshape(40,16).mean(1)*100
            low,high=np.percentile(diffs[resamples].mean(1),[2.5,97.5])
            rows.append(dict(rule=rule,method=name,cut=CUTS[indices[i]],**stats,
                             delta_pp=diffs.mean(),lo=low,hi=high))
            print(rule,name,CUTS[indices[i]],stats)
    with (FOLDER/"validation.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
