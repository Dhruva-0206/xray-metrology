"""Extract maximum connection levels for development images, grouped by scene."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.ndimage import gaussian_filter, label
from src.bridge_v2 import BASE, ROOT, VIEWS, FLUX

MODELS=("image","boundary","projection","combined")
RUNS=BASE/"outputs/bridge_models"
OUT=BASE/"outputs/robustness_v1"


def strength(a,centers):
    """Exact highest four-connected threshold. Also return seed intensity cap."""
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite pixel")
    ij=tuple(np.rint(centers).astype(int).T)
    cap=a[ij].min()
    levels=np.sort(a,axis=None)
    lo,hi=0,int(np.searchsorted(levels,cap,side="right"))
    while hi-lo>1:
        k=(lo+hi)//2
        left,right=label(a>=levels[k])[0][ij]
        if left==right and left:
            lo=k
        else:
            hi=k
    return levels[lo],cap


def extract(job):
    seed,split,model=job
    assert split in ("train","validation")
    folder=RUNS/str(seed)
    run=json.loads((folder/"run.json").read_text())
    assert run["seed"]==seed and "end" in run
    keys=run[split]
    pred=None
    if model in MODELS:
        pred=np.load(folder/f"{split}_{model}.npy",mmap_mode="r")
        assert pred.shape==(len(keys),4,2,2,128,128)
    data=[]
    for i,key in enumerate(keys):
        with np.load(ROOT/split/f"{key:04}.npz") as z:
            centers=z["centers_yx"]
            tags=z["bridge"]
            for j,v in enumerate(VIEWS):
                for k,f in enumerate(FLUX):
                    imgs=z[f"fbp_{v}_{f}"] if pred is None else pred[i,j,k]
                    for slot,t in enumerate(tags):
                        a=imgs[slot]
                        if model=="gaussian":
                            a=gaussian_filter(a,1)
                        data.append([key,v,f,slot,t,*strength(a,centers)])
    return model,split,np.asarray(data)


def main(seed):
    OUT.mkdir(exist_ok=True)
    names=list(MODELS)+(["fbp","gaussian"] if seed==42 else [])
    jobs=[(seed,split,m) for split in ("validation","train") for m in names]
    result={}
    with ProcessPoolExecutor(4) as pool:
        for m,s,d in pool.map(extract,jobs):
            result[s+"_"+m]=d
    for s in ("train","validation"):
        with np.load(BASE/f"outputs/threshold_v1/{s}.npz") as z:
            expected=z["meta"]
            for m in names:
                d=result[s+"_"+m]
                np.testing.assert_array_equal(expected,d[:,:5])
                if seed==42:
                    if m in MODELS:
                        with np.load((RUNS/str(seed))/"calls.npz") as old:
                            ref=old[s][:,6+MODELS.index(m)]
                    else:
                        ref=z["calls"][:,0,["fbp","gaussian"].index(m)]
                    for j,t in enumerate(z["cuts"]):
                        actual=np.where(d[:,6]<t,-1,(d[:,5]>=t).astype(int))
                        np.testing.assert_array_equal(ref[:,j],actual)
    with (OUT/f"{seed}.npz").open("xb") as f:
        np.savez_compressed(f,**result)
    print("Validated",seed,names)


if __name__=="__main__":
    for arg in sys.argv[1:]:
        main(int(arg))
