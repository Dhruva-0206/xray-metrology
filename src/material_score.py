"""Locked 15-view shortcut stress test. Equal weight per scene and domain."""
from hashlib import sha256

import numpy as np

from src.integrated import decide
from src.material_bank import OUT, N, NAMES, GROUPS, VISIBLE, simulate
from src.selected_detector import selected_detector
from src.sensitivity_diagnosis import save

PAIRS = ((2,0),(3,0),(2,3),(4,1),(1,0),(1,2),(1,3),(4,0))


def wins(a,b):
    return (a>b).astype(float)+.5*(a==b)


def estimate(x,weights):
    # Input shape is domain x scene x flux.
    means = x.mean(-1)
    draws = np.einsum("drs,ds->r",weights,means)/means.size
    low,high = np.percentile(draws,[2.5,97.5])
    return dict(mean=x.mean(),lo=low,hi=high)


def audit(group,run,call):
    for n in (0,N//2,N-1):
        _,counts,blur,*_ = simulate((group,n))
        for k,raw in enumerate(counts):
            flux,j = divmod(k,len(NAMES))
            def read(index):
                return raw[:,list(VISIBLE).index(index)]
            history,path = run(read,(2000,20000)[flux],blur)
            if path!=list(VISIBLE) or history[-1][:2]!=(15,call[n,flux,j]):
                raise ValueError((group,n,k,"live mismatch"))
    print(group,"30 live calls verified")


def main():
    run,models,record = selected_detector()
    datasets,groups,manifest = [],[],[]
    for group,first in GROUPS.items():
        path = OUT/f"{group}.npz"
        with np.load(path) as f:
            x = f["X"]
            np.testing.assert_array_equal(f["keys"],np.arange(first,first+N))
            if x.shape!=(N,2,5,26) or not np.isfinite(x).all():
                raise ValueError("Feature layout")
            mass = f["mass"]
            for a,b in ((1,2),(1,3),(0,4)):
                np.testing.assert_array_equal(mass[:,a],mass[:,b])
            np.testing.assert_array_equal(mass[:,1]-mass[:,0],f["extra"])
            scores = models[0].decision_function(x.reshape(-1,26)).reshape(N,2,5)
            call,p,_ = decide(scores,0,record,.95)
            audit(group,run,call)
            datasets.append(dict(call=call.astype(float),p=p,mass=np.broadcast_to(mass[:,None],p.shape),
                                 total=f["totals"].reshape(p.shape)))
            lines = f["line_integral"]
            manifest.append(dict(group=group,sha256=sha256(path.read_bytes()).hexdigest(),
                                 min_extra=f["extra"].min(),max_extra=f["extra"].max(),
                                 min_moved=f["lost"].min(),max_moved=f["lost"].max(),
                                 max_line_difference=np.abs(lines[:,1]-lines[:,2]).max()))
            np.savez(OUT/f"{group}_decisions.npz",scores=scores,call=call,p=p)
            for field,values in (("width",f["width"]),("gap",np.digitize(f["gap"],[1.5,4,5.5])),
                                 ("flux",np.array([2000,20000]))):
                for value in np.unique(values):
                    batch = call[:,values==value] if field=="flux" else call[values==value]
                    groups.append(dict(group=group,field=field,value=value,cases=batch.size//5,
                                       **dict(zip(NAMES,batch.sum((0,1))))))
    save(OUT/"strata.csv",groups)
    save(OUT/"checks.csv",manifest)
    rng = np.random.default_rng(81901)
    weights = rng.multinomial(N,np.ones(N)/N,size=(2,5000)).astype(float)
    rates,contrasts = [],[]
    data = {k:np.stack([d[k] for d in datasets]) for k in datasets[0]}
    for group,sl in (("nominal",slice(0,1)),("shift",slice(1,2)),("pooled",slice(None))):
        call,p,mass,total = [data[k][sl] for k in ("call","p","mass","total")]
        for i,name in enumerate(NAMES):
            rates.append(dict(group=group,variant=name,cases=call[...,i].size,
                              positive=int(call[...,i].sum()),**estimate(call[...,i],weights[sl])))
        for i,j in PAIRS:
            diff = call[...,i]-call[...,j]
            for kind,metric in (("call_delta",diff),("prob_delta",p[...,i]-p[...,j]),
                                ("score_win",wins(p[...,i],p[...,j])),
                                ("mass_win",wins(mass[...,i],mass[...,j])),
                                ("logsum_win",wins(total[...,i],total[...,j]))):
                contrasts.append(dict(group=group,a=NAMES[i],b=NAMES[j],metric=kind,
                                      **estimate(metric,weights[sl])))
    save(OUT/"rates.csv",rates)
    save(OUT/"contrasts.csv",contrasts)
    print(next(r for r in contrasts if r["group"]=="pooled" and r["metric"]=="call_delta"))


if __name__=="__main__":
    main()
