"""Paired reconstruction-template control and raw count observer checks."""
import csv
import numpy as np
from src.ideal_observer import ROOT, OUT, SCALE, THETA, means, save
from src.pilot import backproject


def closest(image, pair):
    # Positive when the connected template has lower squared distance.
    return float(np.sum((image-(pair[0]+pair[1])/2)*(pair[1]-pair[0])))


def main():
    with (OUT/"observations.csv").open() as f:
        rows=list(csv.DictReader(f))
    output=[]
    for key in sorted({int(r["key"]) for r in rows}):
        with np.load(ROOT/"validation"/f"{key:04}.npz") as z:
            order=z["bridge"].argsort()
            ideal=z["ideal"][order]
            blur=float(z["blur"])
            cache={}
            for r in rows:
                if int(r["key"])!=key:
                    continue
                v,f,slot=[int(r[k]) for k in ("views","flux","slot")]
                if (v,f) not in cache:
                    mu=means(ideal,blur,v,f)
                    cache[v,f]=np.stack([backproject(-np.log(p/f)/SCALE,THETA[::120//v]) for p in mu])
                image=z[f"fbp_{v}_{f}"][slot]
                score=closest(image,cache[v,f])
                assert score!=0
                output.append(dict(**r,template=int(score>0),template_score=score))
    assert len(output)==640
    save("templates.csv",output)
    groups=[]
    for v in (0,15,30,60,120):
        group=[r for r in output if not v or int(r["views"])==v]
        for name in ("oracle","template","clean","fbp","cnn"):
            y=np.array([int(r["truth"]) for r in group])
            p=np.array([int(r[name]) for r in group])
            groups.append(dict(views=v or "all",method=name,n=len(y),
                               miss=int(((y==1)&(p==0)).sum()),
                               alarm=int(((y==0)&(p==1)).sum()),review=int((p<0).sum())))
    save("stages.csv",groups)
    for r in groups[:5]:
        print(r)
    with (OUT/"pair_rates.csv").open() as f:
        rates=list(csv.DictReader(f))
    for kind in ("original","fixed"):
        for v in (15,30,60,120):
            subset=[r for r in rates if int(r[kind]) and int(r["views"])==v]
            assert np.mean([float(r["error"]) for r in subset])<=np.mean(
                [float(r["upper"]) for r in subset])
    print("Group mean estimates below analytic upper bounds in this run.")


if __name__=="__main__":
    main()
