"""Score the locked V3 holdout. No model selection on these outcomes."""
import json
from hashlib import sha256
from itertools import product

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from src.acquisition_cost import GRID, PRIMARY, components, loss, policies
from src.bridge_v2 import WIDTHS
from src.final_v3_bank import ARMS, GROUP, N, OUT, check, simulate
from src.integrated import BUDGETS, VISIBLE
from src.selected_detector import selected_detector
from src.sensitivity_diagnosis import save
from src.stopping_score import reliability

PRIMARY_NAME = "initial_15"
CONTROLS = ("adaptive_stop90","adaptive_stop95","adaptive_25")


def read(group):
    path = OUT/f"{group}.npz"
    manifest = json.loads((OUT/"manifest.json").read_text())
    if sha256(path.read_bytes()).hexdigest()!=manifest[group]:
        raise ValueError("Bank hash mismatch")
    with np.load(path) as z:
        np.testing.assert_array_equal(z["keys"],GROUP[group]+np.arange(N))
        x,y,a = z["X"],z["y"],z["angles"]
    if (x.shape!=(N,4,len(ARMS),len(BUDGETS),26) or not np.isfinite(x).all()
            or y.shape!=(N,4) or not np.isin(y,[0,1]).all()):
        raise ValueError("Invalid features or labels")
    np.testing.assert_array_equal(y[:,:2],y[:,2:])
    np.testing.assert_array_equal(y.sum(1),np.full(N,2))
    if (a.shape!=(N,4,len(ARMS),25) or not (a[...,:15]==VISIBLE).all() or
            np.any(np.diff(np.sort(a),axis=-1)==0) or a.min()<0 or a.max()>=120):
        raise ValueError("Invalid angles")
    for i in range(1,len(ARMS)):
        np.testing.assert_array_equal(x[:,:,0,0],x[:,:,i,0])
    return x,y.astype(bool)


def audit(run,group,y,calls):
    for s in (0,N//2,N-1):
        _,counts,blur,labels = simulate((group,GROUP[group]+s,s))
        np.testing.assert_array_equal(y[s],np.tile(labels,2))
        for k in range(4):
            seen = []

            def read_column(j):
                if j not in VISIBLE or j in seen:
                    raise ValueError("Unpaid or duplicate view")
                seen.append(j)
                return counts[k,:,j]

            history,path = run(read_column,(2000,20000)[k//2],blur)
            if seen!=list(VISIBLE) or path!=seen or history[-1][:2]!=(15,calls[s,k]):
                raise ValueError("Live mismatch")
    print(group,"12 live checks passed",flush=True)


def estimate(values,indices):
    # Domain x scene. Apply identical scene indices to paired differences.
    draws = np.mean([v[ix].mean(1) for v,ix in zip(values,indices,strict=True)],axis=0)
    lo,hi = np.percentile(draws,[2.5,97.5])
    return dict(mean=values.mean(),lo=lo,hi=hi)


def series(c):
    return dict(sensitivity=1-c[...,0],specificity=1-c[...,1],
                views=15+c[...,2:].mean(-1),cost=loss(c,*PRIMARY))


def main():
    check()
    run,models,record = selected_detector()
    rng = np.random.default_rng(71901)
    samples = rng.integers(N,size=(len(GROUP),5000,N))
    results,summary,strata,intervals,comparisons,grid = {},[],[],[],[],[]
    for d,group in enumerate(GROUP):
        x,y = read(group)
        scores = np.stack([m.decision_function(x[...,j,:].reshape(-1,26)).reshape(x.shape[:3])
                           for j,m in enumerate(models)],axis=-1)
        np.savez(OUT/f"{group}_scores.npz",scores=scores)
        results[group] = {}
        for name,call,v in policies(scores,record):
            c = components(y,call,v)
            results[group][name] = c
            arm = name.rsplit("_",1)[0]
            i = 0 if name==PRIMARY_NAME else ARMS.index(arm)
            idx = np.searchsorted(BUDGETS,v-15)
            z = np.take_along_axis(scores[:,:,i],idx[...,None],axis=-1)[...,0]
            p = expit(z/np.array(record["temperatures"])[idx])
            if name==PRIMARY_NAME:
                audit(run,group,y,call)
            summary.append(dict(group=group,policy=name,miss=(y&~call).sum(),
                                alarm=(~y&call).sum(),auc=roc_auc_score(y.ravel(),p.ravel()),
                                brier=np.mean((y-p)**2),ece=reliability(p,y),
                                **{k:a.mean() for k,a in series(c).items()}))
            if name not in (PRIMARY_NAME,*CONTROLS):
                continue
            width = np.arange(N)%len(WIDTHS)
            for field,groups in (("neck",[(w,width==j) for j,w in enumerate(WIDTHS)]),
                                 ("flux",[(f,np.arange(4)//2==j) for j,f in enumerate((2000,20000))])):
                for value,mask in groups:
                    sl = (mask,slice(None)) if field=="neck" else (slice(None),mask)
                    truth,pred = y[sl],call[sl]
                    strata.append(dict(group=group,policy=name,field=field,value=value,
                                       positives=truth.sum(),miss=(truth&~pred).sum(),
                                       negatives=(~truth).sum(),alarm=(~truth&pred).sum()))
            for j,w in enumerate(WIDTHS):
                keep = width==j
                ix = rng.integers(keep.sum(),size=(1,5000,keep.sum()))
                intervals.append(dict(group=group,policy=name,metric=f"sensitivity_{w}px",
                                      **estimate(1-c[None,keep,0],ix)))
    data = {name:np.stack([results[g][name] for g in GROUP]) for name in results["nominal"]}
    for name in (PRIMARY_NAME,*CONTROLS):
        metrics = series(data[name])
        for group,sl in (("nominal",slice(0,1)),("shift",slice(1,2)),("pooled",slice(None))):
            for key,values in metrics.items():
                intervals.append(dict(group=group,policy=name,metric=key,
                                      **estimate(values[sl],samples[sl])))
                if name!=PRIMARY_NAME:
                    delta = series(data[PRIMARY_NAME])[key]-values
                    comparisons.append(dict(group=group,control=name,metric=key,
                                            **estimate(delta[sl],samples[sl])))
    for p,m,cost in product(*GRID):
        row = dict(prevalence=p,miss_cost=m,view_cost=cost)
        row.update({name:loss(c,p,m,cost).mean() for name,c in data.items()})
        grid.append(row)
    for name,rows in (("summary",summary),("strata",strata),("intervals",intervals),
                      ("paired",comparisons),("grid",grid)):
        save(OUT/f"{name}.csv",rows)
    print(next(r for r in comparisons if r["control"]=="adaptive_stop95"
               and r["metric"]=="cost" and r["group"]=="pooled"))


if __name__=="__main__":
    main()
