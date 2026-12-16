"""Decision audit on validation. No tuning or replacement calls."""
import csv
import numpy as np
from src.score_review import policy, OUT, ROOT
from src.local_edits import evidence

DEST=OUT.parent/"failure_v1"


def perturbations(data):
    for name,cost in data.items():
        yield name,evidence(cost),cost.min(1)
    c=data["replay"]
    for j,name in [(0,"narrow"),(2,"wide")]:
        yield name,c[:,j]-c[:,j+3],np.minimum(c[:,j],c[:,j+3])


def stats(y,call,defer):
    return dict(n=int(y.size),bridges=int(y.sum()),reviews=int(defer.sum()),
                misses=int((y&~call&~defer).sum()),alarms=int((~y&call&~defer).sum()),
                caught_misses=int((y&~call&defer).sum()),caught_alarms=int((~y&call&defer).sum()))


def write(name,rows):
    with (DEST/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    summary=[]; swaps=[]; strata=[]; details=[]
    tie=np.random.default_rng(26405).permutation(640)
    for arm in ("all","withheld"):
        with np.load(OUT/f"{arm}_decisions.npz") as z:
            x,meta=z["features"],z["metadata"]
            margin,_,_,original=z["defer_64"]
        call=x[:,0]>=.5
        with np.load(DEST/f"{arm}.npz") as z:
            data={k:z[k].reshape(640,6) for k in z.files}
        decisions={}
        for name,score,best in perturbations(data):
            check=x.copy()
            check[:,3]=score
            d=policy(check,64,tie)[3]
            assert d.sum()==64 and np.isfinite(score).all()
            if name=="replay":
                np.testing.assert_array_equal(d,original)
                np.testing.assert_allclose(score,x[:,3],rtol=.001,atol=.01)
            decisions[name]=(d,score,best)
        # Only now use class labels and geometry parameters.
        y=meta[:,4].astype(bool)
        assert y.sum()==320
        for name,(d,score,best) in decisions.items():
            summary.append(dict(arm=arm,variant=name,**stats(y,call,d),
                                replaced=int((original&~d).sum()),
                                signs=int(((score>0)!=(x[:,3]>0)).sum()),
                                all_edits_worse=int((best>0).sum()),
                                favors_join=int((score>0).sum())))
        for group,idx in {"margin_only":margin&~original,"projection_only":original&~margin,
                          "both":margin&original,"neither":~(margin|original)}.items():
            swaps.append(dict(arm=arm,group=group,scenes=len(np.unique(meta[idx,0])),
                              bridges=int(y[idx].sum()),n=int(idx.sum()),
                              caught_misses=int((idx&y&~call).sum()),caught_alarms=int((idx&~y&call).sum())))
        width=[]; gap=[]
        for key in meta[::16,0]:
            with np.load(ROOT/"validation"/f"{int(key):04}.npz") as z:
                width.extend([float(z["neck_px"])]*16)
                gap.extend([float(z["gap_px"])]*16)
        width=np.array(width)
        gap=np.array(gap)
        cost=data["replay"]
        for i,(key,v,f,slot,t) in enumerate(meta.astype(int)):
            details.append(dict(arm=arm,key=key,views=v,flux=f,slot=slot,truth=t,
                                width=width[i],gap=gap[i],score=x[i,0],evidence=x[i,3],
                                open_cost=min(cost[i,:3]),join_cost=min(cost[i,3:]),
                                margin=int(margin[i]),projection=int(original[i])))
        for field,values,eligible in [("views",meta[:,1],np.ones(640,bool)),
                                      ("flux",meta[:,2],np.ones(640,bool)),
                                      ("width",width,y),("gap_bin",np.digitize(gap,[1.5,4,5.5]),~y),
                                      ("worse",cost.min(1)>0,np.ones(640,bool))]:
            for value in np.unique(values):
                idx=(values==value)&eligible
                for name,d in [("margin",margin),("projection",original)]:
                    strata.append(dict(arm=arm,field=field,value=value,policy=name,
                                       **stats(y[idx],call[idx],d[idx])))
    write("stress.csv",summary)
    write("swaps.csv",swaps)
    write("strata.csv",strata)
    write("cases.csv",details)
    print("Verified both original review masks. Scored",len(summary),"settings.")


if __name__=="__main__":
    main()
