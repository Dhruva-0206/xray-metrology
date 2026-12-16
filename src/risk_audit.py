"""Explore cohort-level tradeoffs on the same paired V2 validation records."""
import csv
import hashlib
import json
import numpy as np
from src.matched_review import DEST, ARMS, SEEDS, QUOTAS, TIE
from src.score_review import outcomes
from src.risk_policy import NAMES, allocate

OUT=DEST.parent/"risk_v1"


def paired(x,y):
    rng=np.random.default_rng(26410)
    samples=[]
    for _ in range(50):
        i=(16*rng.integers(40,size=(100,40,1))+np.arange(16)).reshape(100,640)
        s=rng.integers(5,size=(100,5))
        b=x[s[:,:,None],i[:,None,:]]
        d=allocate(b,64,TIE[i][:,None,:])
        a,f=outcomes(b,y[i][:,None,:],d)
        samples.append(np.stack((a,f),-1).mean(1))
    draws=np.concatenate(samples)
    return draws


def save(name,rows):
    with (OUT/name).open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=False)
    records=[]; summary=[]; intervals=[]; inputs={}
    for arm in ARMS:
        path=DEST/f"{arm}_policies.npz"
        inputs[arm]=hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as z:
            meta,x=z["meta"],z["x"]
            np.testing.assert_array_equal(z["seeds"],SEEDS)
            assert x.shape==(5,640,4) and len(np.unique(meta[:,0]))==40
            assert (meta[:,0].reshape(40,16)==meta[::16,0,None]).all()
            assert (meta[:,4].reshape(40,16).sum(1)==8).all()
            masks={}
            for q in QUOTAS:
                d=allocate(x,q,TIE)
                assert (d.sum(-1)==q).all()
                np.testing.assert_array_equal(d[:,:2],z[f"defer_{q}"][:,[1,3]])
                masks[str(q)]=d
        np.savez_compressed(OUT/f"{arm}_masks.npz",names=NAMES,meta=meta,seeds=SEEDS,**masks)
        y=meta[:,4].astype(int)
        for q in QUOTAS:
            d=masks[str(q)]
            misses,alarms=outcomes(x,y,d)
            passes=x[:,None,:,0]<.5
            releases=(passes&~d&(y==0)).sum(-1)
            pass_slots=(passes&d).sum(-1)
            for j,m in enumerate(NAMES):
                for k,s in enumerate(SEEDS):
                    records.append(dict(arm=arm,quota=q,policy=m,seed=s,
                        misses=misses[k,j],alarms=alarms[k,j],releases=releases[k,j],
                        pass_slots=pass_slots[k,j],mandatory=int((x[k,:,1]<.5).sum())))
                summary.append(dict(arm=arm,quota=q,policy=m,misses=misses[:,j].mean(),
                    alarms=alarms[:,j].mean(),correct_releases=releases[:,j].mean(),
                    pass_slots=pass_slots[:,j].mean(),risk=(misses[:,j]+alarms[:,j]).mean()/(640-q)))
            if q==64:
                draws=paired(x,y)
                for j,b in [(2,0),(3,0),(4,0),(2,5),(3,6),(4,7)]:
                    lo,hi=np.percentile(draws[:,j]-draws[:,b],[2.5,97.5],axis=0)
                    intervals.append(dict(arm=arm,policy=NAMES[j],vs=NAMES[b],
                        miss_delta=(misses[:,j]-misses[:,b]).mean(),miss_lo=lo[0],miss_hi=hi[0],
                        alarm_delta=(alarms[:,j]-alarms[:,b]).mean(),alarm_lo=lo[1],alarm_hi=hi[1]))
        print("Verified",arm,flush=True)
    save("per_seed.csv",records)
    save("summary.csv",summary)
    save("paired.csv",intervals)
    (OUT/"inputs.json").write_text(json.dumps(inputs,indent=2))


if __name__=="__main__":
    main()
