"""Run via python -m src.log_run src.detectability. Development splits only."""
from collections import defaultdict
import csv
import json
import numpy as np
from scipy.ndimage import gaussian_filter
from src.bridge_v2 import BASE, ROOT, connected, VIEWS, FLUX

OUT = BASE/"outputs/detectability_v1"
METHODS = ["fbp","gaussian","image","boundary","projection","combined"]


def call(image, centers, adj):
    if not np.isfinite(image).all():
        raise ValueError("nonfinite")
    try:
        return int(connected(image>=.5,centers,adj==8))
    except ValueError:
        return -1


def records(split):
    for path in sorted((ROOT/split).glob("*.npz")):
        y=np.load(OUT/split/(path.stem+".npy"))
        assert y.shape==(4,8,2,128,128)
        with np.load(path) as z:
            seeds=z["centers_yx"]
            clean=z["clean"]
            for h,(v,f) in enumerate((v,f) for v in VIEWS for f in FLUX):
                scans=z[f"fbp_{v}_{f}"]
                for slot,truth in enumerate(z["bridge"]):
                    gap=float(z["gap_px"])
                    band=["0.35-1.5","1.5-4","4-5.5","5.5-6.5"][np.searchsorted([1.5,4,5.5],gap,side="right")]
                    raw=scans[slot]
                    images=[raw,gaussian_filter(raw,1),*y[:,h,slot]]
                    for adj in (4,8):
                        c=call(clean[slot],seeds,adj)
                        calls=[call(im,seeds,adj) for im in images]
                        for m,p in zip(METHODS,calls):
                            yield dict(split=split,key=int(path.stem),slot=slot,adj=adj,views=v,
                                       flux=f,blur=float(z["blur"]),width=float(z["neck_px"]),
                                       gap=gap,band=band,truth=int(truth),clean=c,fbp=calls[0],
                                       method=m,pred=p)


def totals(rows):
    t,c,b,p=np.array([[r[k] for k in ("truth","clean","fbp","pred")] for r in rows]).T
    bridge=t==1
    opened=t==0
    lost=bridge&(b==1)&(p==0)
    invented=opened&(b==0)&(p==1)
    return dict(bridges=sum(bridge),opens=sum(opened),miss=sum(bridge&(p==0)),
                alarm=sum(opened&(p==1)),review=sum(p==-1),
                visible_fbp=sum(bridge&(b==1)),lost=sum(lost),lost_clean_visible=sum(lost&(c==1)),
                clear_fbp=sum(opened&(b==0)),invented=sum(invented),
                invented_clean_clear=sum(invented&(c==0)),
                recovered=sum(bridge&(b==0)&(p==1)),cleared=sum(opened&(b==1)&(p==0)))


def save(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    assert json.loads((OUT/"inference.json").read_text())["names"]==METHODS[2:]
    groups=defaultdict(list)
    summaries=[]
    for split,n in [("validation",40),("train",200)]:
        rows=list(records(split))
        assert len(rows)==n*16*2*len(METHODS)
        save(split+"_calls.csv",rows)
        for r in rows:
            for field in ("all","views","blur","flux","width","band","clean","width_views","gap_views"):
                if field in ("width","width_views") and not r["truth"]: continue
                if field in ("band","gap_views") and r["truth"]: continue
                val=r.get(field,"all")
                if field=="width_views": val=f"{r['width']}/{r['views']}"
                if field=="gap_views": val=f"{r['band']}/{r['views']}"
                if field=="clean": val="correct" if r["truth"]==r["clean"] else "wrong"
                groups[r["adj"],r["method"],field,val].append(r)
        for (a,m,field,val),group in groups.items():
            summary=dict(split=split,adj=a,method=m,field=field,value=val,
                         scenes=len(set(r["key"] for r in group)),**totals(group))
            summaries.append(summary)
        groups.clear()
        print(split,len(rows),flush=True)
        if split=="validation":
            intervals=[]
            keys=sorted({r["key"] for r in rows})
            indices=np.random.default_rng(26402).integers(0,n,(10000,n))
            for m in METHODS[1:]:
                for t in (0,1):
                    vals=defaultdict(list)
                    for r in rows:
                        if r["adj"]==4 and r["truth"]==t and r["method"]==m:
                            # A missing seed requires review. Include it as unresolved in this composite endpoint.
                            vals[r["key"]].append(int(r["pred"]!=t)-int(r["fbp"]!=t))
                    assert all(len(vals[k])==8 for k in keys)
                    d=np.array([np.mean(vals[k]) for k in keys])*100
                    lo,hi=np.percentile(d[indices].mean(1),[2.5,97.5])
                    intervals.append(dict(method=m,truth=t,error_or_review_delta_pp=d.mean(),lo=lo,hi=hi))
            save("paired_deltas.csv",intervals)
    save("summary.csv",summaries)


if __name__=="__main__":
    main()
