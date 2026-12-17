"""No-fit evaluation of the archived classifiers and their original cutoffs."""
from hashlib import sha256

import numpy as np

from src.material_score import estimate, wins
from src.neck_live import detector
from src.neck_score import scores
from src.sensitivity_diagnosis import save
from src.unseen_bank import (OUT, N, GROUPS, NAMES, SHAPES, MODES, LOCK, VISIBLE,
                             load_models, simulate)


def metrics(p,t):
    call = (p>=t).astype(float)
    result = {name:call[...,i] for i,name in enumerate(NAMES[:5])}
    result["sensitivity"] = (call[...,1]+call[...,4])/2
    cuts = call[...,5:].reshape(*p.shape[:-1],len(SHAPES),len(MODES))
    ranks = wins(p[...,1,None],p[...,5:]).reshape(cuts.shape)
    for i,shape in enumerate(SHAPES):
        result[shape] = cuts[...,i,:].mean(-1)
        result[shape+"_win"] = ranks[...,i,:].mean(-1)
        for j,mode in enumerate(MODES):
            result[shape+"_"+mode] = cuts[...,i,j]
    result["unseen"] = cuts[...,1:,:].mean((-2,-1))
    result["unseen_win"] = ranks[...,1:,:].mean((-2,-1))
    for j,mode in enumerate(MODES):
        result["unseen_"+mode] = cuts[...,1:,j].mean(-1)
    result["vs_center"] = result["unseen"]-result["center"]
    return result


def audit(group,inspect,p):
    for n in (0,N//2,N-1):
        _,counts,blur,_ = simulate((group,n))
        for k,raw in enumerate(counts):
            seen = []

            def read(j):
                seen.append(j)
                return raw[:,list(VISIBLE).index(j)]

            f,j = divmod(k,len(NAMES))
            score,_ = inspect(read,(2000,20000)[f],blur)
            np.testing.assert_array_equal(seen,VISIBLE)
            np.testing.assert_allclose(score,p[n,f,j],rtol=0,atol=1e-10)
    print(group,90,"live traces passed",flush=True)


def main():
    models,lock = load_models(LOCK)
    inspect = detector(LOCK)
    banks,checks = [],[]
    for group,first in GROUPS.items():
        path = OUT/f"{group}.npz"
        with np.load(path) as z:
            np.testing.assert_array_equal(z["keys"],np.arange(first,first+N))
            np.testing.assert_array_equal(z["names"],NAMES)
            x,meta = z["X"],z["meta"]
        if (x.shape!=(N,2,len(NAMES),47) or not np.isfinite(x).all()
                or meta[:,0].min()<1.5 or meta[:,4:].min()<=0):
            raise ValueError("Invalid feature bank")
        np.testing.assert_array_equal(meta[:,1],np.tile([.5,1,2,3,5],N//5))
        pred = scores(models,x)
        audit(group,inspect,pred["combined"])
        checks.append(dict(group=group,sha256=sha256(path.read_bytes()).hexdigest(),
                           scenes=N,sign_plus=(meta[:,2]>0).sum(),min_gap=meta[:,0].min(),
                           max_gap=meta[:,0].max(),min_removed=meta[:,4:].min()))
        banks.append(pred)
    values = {name:np.stack([b[name] for b in banks]) for name in models}
    np.savez(OUT/"predictions.npz",**values)
    values["original"] = values["frozen"]
    thresholds = dict(lock["thresholds"],original=lock["old_threshold"])
    rng = np.random.default_rng(101903)
    weights = rng.multinomial(N,np.ones(N)/N,size=(2,5000)).astype(float)
    summary,paired,strata = [],[],[]
    for group,sl in (("nominal",slice(0,1)),("shift",slice(1,2)),("pooled",slice(None))):
        results = {}
        for name,p in values.items():
            m = metrics(p[sl],thresholds[name])
            results[name] = m
            summary.append(dict(group=group,method=name,threshold=thresholds[name],
                                **{k:v.mean() for k,v in m.items()}))
            for field,labels in (("width",(.5,1,2,3,5)),("flux",(2000,20000))):
                for j,label in enumerate(labels):
                    subset = {k:(v[:,j::5,:] if field=="width" else v[:,:,j])
                              for k,v in m.items()}
                    strata.append(dict(group=group,method=name,field=field,value=label,
                                       **{k:v.mean() for k,v in subset.items()}))
        for ref in ("frozen","original","base","topology","hard"):
            for metric,v in results["combined"].items():
                paired.append(dict(group=group,reference=ref,metric=metric,
                                   **estimate(v-results[ref][metric],weights[sl])))
        for metric in ("unseen","sensitivity","unseen_win","vs_center"):
            paired.append(dict(group=group,reference="absolute",metric=metric,
                               **estimate(results["combined"][metric],weights[sl])))
    for key,rows in (("checks",checks),("summary",summary),("paired",paired),("strata",strata)):
        save(OUT/f"{key}.csv",rows)
    print(next(r for r in paired if r["group"]=="pooled" and r["metric"]=="unseen"))


if __name__=="__main__":
    main()
