"""Paired review policies. Use the labels only for scoring."""
import csv
import json
import numpy as np
from scipy.stats import rankdata
from src.local_edits import alternatives, evidence
from src.withheld import OUT
from src.bridge_v2 import ROOT, BASE, connected
from src.connection_scores import strength
from src.review_baseline import decisions

NAMES=("margin","global","local_image","local_projection")
RUN=BASE/"outputs/horizon_v1/42"


def ranking(score,features):
    # Lower ranks reviewed first. Contradiction means poor support for current call.
    side=np.where(score>=.5,1,-1)
    rank=lambda x:rankdata(x,axis=-1)
    m=rank(abs(score-.5))
    return [m,rank(-features[...,0]),m+rank(side*features[...,2]),
            m+rank(side*features[...,1])]


def policy(x,quota,tie):
    scores=x[...,0]
    missing=x[...,1]<.5
    if (missing.sum(-1)>quota).any():
        raise ValueError("Mandatory reviews exceed budget")
    choices=[]
    for priority in ranking(scores,x[...,2:]):
        order=np.lexsort((tie,priority,~missing),axis=-1)
        defer=np.zeros_like(missing)
        np.put_along_axis(defer,order[...,:quota],True,axis=-1)
        choices.append(defer)
    return np.stack(choices,axis=-2)


def outcomes(x,y,defer):
    call=(x[...,0]>=.5)[...,None,:]
    truth=y[...,None,:].astype(bool)
    miss=(truth&~call&~defer).sum(-1)
    alarm=(~truth&call&~defer).sum(-1)
    return miss,alarm


def bootstrap(x,y,tie):
    rng=np.random.default_rng(26407)
    draws=[]
    for _ in range(50):
        idx=(16*rng.integers(40,size=(100,40,1))+np.arange(16)).reshape(100,-1)
        d=policy(x[idx],64,tie[idx])
        miss,alarm=outcomes(x[idx],y[idx],d)
        draws.append(np.stack([miss-miss[:,:1],alarm-alarm[:,:1]],axis=-1))
    return np.percentile(np.concatenate(draws),[2.5,97.5],axis=0)


def verify(arm,ref):
    images=np.load(OUT/f"{arm}_images.npy").reshape(640,128,128)
    scores=np.load(OUT/f"{arm}_scores.npy").reshape(640,15)
    np.testing.assert_allclose(scores[:,1],evidence(scores[:,3:9]))
    np.testing.assert_allclose(scores[:,2],evidence(scores[:,9:15]))
    rows=[]
    invalid=0
    for i,key in enumerate(json.loads((RUN/"run.json").read_text())["validation"]):
        with np.load(ROOT/"validation"/f"{key:04}.npz") as z:
            centers=z["centers_yx"]
            tags=z["bridge"]
        for k in range(16*i,16*i+16):
            assert ref[k,0]==key and ref[k,4]==tags[k%2]
            im=images[k]
            s,cap=strength(im,centers)
            if cap>=.5:
                edits=alternatives(im,centers)
                if [connected(a>=.5,centers) for a in edits[1:]]!=[False]*3+[True]*3:
                    invalid+=1
            rows.append([s,cap,*scores[k,:3]])
    print(arm,"invalid candidate sets",invalid,flush=True)
    assert invalid==0
    x=np.asarray(rows)
    if arm=="all":
        np.testing.assert_allclose(x[:,:2],ref[:,5:])
    return x


def main():
    with np.load(RUN/"connection_scores.npz") as z:
        ref=z["image"]
    y=ref[:,4]
    assert y.sum()==320
    tie=np.random.default_rng(26405).permutation(640)
    rows=[]
    for arm in ("all","withheld"):
        x=verify(arm,ref)
        intervals=bootstrap(x,y,tie)
        save=dict(features=x,metadata=ref[:,:5],methods=NAMES)
        for q in (32,64,128):
            d=policy(x,q,tie)
            if arm=="all":
                np.testing.assert_array_equal(d[0],decisions(ref,q))
            save["defer_"+str(q)]=d
            misses,alarms=outcomes(x,y,d)
            for i,m in enumerate(NAMES):
                miss,alarm=int(misses[i]),int(alarms[i])
                ranges=intervals[:,i,:].T.flatten() if q==64 else [""]*4
                rows.append([arm,q,m,int((x[:,1]<.5).sum()),miss,alarm,
                             int(((x[:,0]<.5)&(y==0)&~d[i]).sum()),
                             int((y*d[i]).sum()),(miss+alarm)/(640-q),*ranges])
        np.savez_compressed(OUT/f"{arm}_decisions.npz",**save)
    with (OUT/"review.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("arm quota method mandatory misses alarms correct_releases deferred_bridges risk miss_lo miss_hi alarm_lo alarm_hi".split())
        w.writerows(rows)
    print("Scored",len(rows),"comparisons")


if __name__=="__main__":
    main()
