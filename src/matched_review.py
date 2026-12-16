"""Within-seed review ablation on V2 validation. Never train on the labels."""
import csv
import numpy as np
from scipy.stats import rankdata
from src.fit_replicas import DEST, SEEDS, ARMS
from src.connection_scores import OUT
from src.score_review import policy, outcomes

NAMES=("margin","image","counts","combined")
QUOTAS=(32,64,128)
TIE=np.random.default_rng(26405).permutation(640)


def preference(costs):
    if costs.shape[-1]!=12 or not np.isfinite(costs).all():
        raise ValueError("Expected twelve finite template costs")
    c=costs.reshape(*costs.shape[:-1],3,4)
    return c[...,0].min(-1)-c[...,1:].min((-1,-2))


def select(x,quota,tie):
    # x columns are connection strength, max seed cutoff, image and count evidence.
    margin=rankdata(abs(x[...,0]-.5),axis=-1)
    side=np.where(x[...,0]>=.5,1,-1)
    im=rankdata(side*x[...,2],axis=-1)
    ct=rankdata(side*x[...,3],axis=-1)
    missing=x[...,1]<.5
    if (missing.sum(-1)>quota).any():
        raise ValueError("Mandatory reviews exceed quota")
    result=[]
    for scores in (margin,margin+im,margin+ct,2*margin+im+ct):
        order=np.lexsort((tie,scores,~missing),axis=-1)
        d=np.zeros_like(missing)
        np.put_along_axis(d,order[...,:quota],True,axis=-1)
        result.append(d)
    return np.stack(result,axis=-2)


def load(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    with np.load(OUT/"42.npz") as ref:
        meta=ref["validation_image"][:,:5]
    data=[]
    for seed in SEEDS:
        values=np.load(DEST/f"{seed}_{arm}_scores.npy")
        cost=np.load(DEST/f"{seed}_{arm}_costs.npy")
        if arm=="all":
            with np.load(OUT/f"{seed}.npz") as old:
                np.testing.assert_array_equal(old["validation_image"],np.column_stack([meta,values[:,:2]]))
        evidence=preference(cost)
        data.append(np.column_stack([values[:,:2],evidence[:,1],evidence[:,0]]))
        print(arm,seed,"weak fits",int(values[:,2].sum()),flush=True)
    assert len(np.unique(meta[:,0]))==40 and (meta[:,0].reshape(40,16)==meta[::16,0,None]).all()
    assert np.all(meta[:,4].reshape(40,16).sum(1)==8)
    return np.stack(data),meta


def bootstrap(x,y):
    # Cluster resampling with shared draws for each method. Re-rank every cohort.
    rng=np.random.default_rng(26409)
    draws=[]
    for _ in range(50):
        idx=(16*rng.integers(40,size=(100,40,1))+np.arange(16)).reshape(100,640)
        seeds=rng.integers(5,size=(100,5))
        b=x[seeds[:,:,None],idx[:,None,:]]
        tie=np.broadcast_to(TIE[idx][:,None,:],b.shape[:-1])
        d=select(b,64,tie)
        miss,alarm=outcomes(b,y[idx][:,None,:],d)
        draws.append(np.stack([miss,alarm],axis=-1).mean(1))
    draws=np.concatenate(draws)
    return np.percentile(draws-draws[:,1:2],[2.5,97.5],axis=0)


def write(name,rows):
    with (DEST/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    records=[]; summary=[]
    for arm in ARMS:
        x,meta=load(arm)
        y=meta[:,4].astype(int)
        intervals=bootstrap(x,y)
        output=dict(x=x,meta=meta,names=NAMES,seeds=SEEDS)
        for quota in QUOTAS:
            d=select(x,quota,np.broadcast_to(TIE,x.shape[:-1]))
            assert (d.sum(-1)==quota).all()
            output[f"defer_{quota}"]=d
            for k in range(len(SEEDS)):
                legacy=np.column_stack([x[k,:,:2],np.zeros(len(y)),x[k,:,3],x[k,:,2]])
                np.testing.assert_array_equal(d[k,:3],policy(legacy,quota,TIE)[[0,2,3]])
            miss,alarm=outcomes(x,y,d)
            for j,name in enumerate(NAMES):
                for k,seed in enumerate(SEEDS):
                    auto=~d[k,j]
                    records.append(dict(arm=arm,quota=quota,method=name,seed=seed,
                        misses=miss[k,j],alarms=alarm[k,j],
                        correct_releases=int((auto&(y==0)&(x[k,:,0]<.5)).sum()),
                        switched=int((d[k,j]&~d[k,1]).sum())))
                diff=miss[:,j]-miss[:,1]
                ranges=intervals[:,j,:].T.flatten() if quota==64 else [""]*4
                summary.append(dict(arm=arm,quota=quota,method=name,
                    misses=miss[:,j].mean(),alarms=alarm[:,j].mean(),
                    risk=(miss[:,j]+alarm[:,j]).mean()/(640-quota),
                    miss_delta_vs_image=diff.mean(),better_seeds=int((diff<0).sum()),
                    miss_lo=ranges[0],miss_hi=ranges[1],alarm_lo=ranges[2],alarm_hi=ranges[3]))
        np.savez_compressed(DEST/f"{arm}_policies.npz",**output)
    write("per_seed.csv",records)
    write("summary.csv",summary)
    print(len(records),"seed comparisons complete")


if __name__=="__main__":
    main()
