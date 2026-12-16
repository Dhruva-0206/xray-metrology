"""Known-twin ideal observer. Development diagnosis only, never an inference feature."""
import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.ndimage import gaussian_filter1d
from src.bridge_v2 import BASE, ROOT, VIEWS, FLUX, SCALE, THETA, connected, radon

OUT=BASE/"outputs/ideal_v1"
DRAWS=256
SEED=26408
TOTAL=240000


def means(ideal,blur,views,flux):
    # Reproduce the generator's floating point operations before converting to double.
    trans=gaussian_filter1d(np.exp(-SCALE*ideal),blur,axis=1)
    return (flux*trans[:,:,::120//views]).astype(float)


def llr(counts,mu):
    """Log likelihood of connected relative to open. Equal priors and costs."""
    a,b=mu
    return np.sum(counts*np.log(b/a)-(b-a),axis=-1)


def bound(mu):
    return .5*np.exp(-.5*np.sum((np.sqrt(mu[1])-np.sqrt(mu[0]))**2))


def simulate(mu,key,views,flux):
    a,b=mu
    keep=a!=b
    rates=mu[:,keep]
    errors=[]
    for label in (0,1):
        rng=np.random.default_rng([SEED,key,views,flux,label])
        obs=rng.poisson(rates[label],size=(DRAWS,keep.sum()))
        score=llr(obs,rates)
        errors.append(float(np.mean((score<0 if label else score>0)+.5*(score==0))))
    return errors


def process(job):
    key,check=job
    with np.load(ROOT/"validation"/f"{key:04}.npz") as z:
        assert z["key"]==key and z["scale"]==SCALE
        order=np.argsort(z["bridge"])
        np.testing.assert_array_equal(z["bridge"][order],[0,1])
        ideal=z["ideal"][order]
        clean=z["clean"][order]
        centers=z["centers_yx"]
        blur=float(z["blur"])
        if check:
            for x,p in zip(clean,ideal):
                np.testing.assert_allclose(radon(x,THETA),p,atol=1e-5)
        info=dict(key=key,width=float(z["neck_px"]),gap=float(z["gap_px"]),blur=blur)
        pairs=[]; cases=[]
        for v in VIEWS:
            for f in sorted(set([*FLUX,TOTAL//v])):
                mu=means(ideal,blur,v,f).reshape(2,-1)
                fa,miss=simulate(mu,key,v,f)
                pairs.append(dict(**info,views=v,flux=f,fixed=int(v*f==TOTAL),
                                  original=int(f in FLUX),false_alarm=fa,miss=miss,
                                  error=(fa+miss)/2,upper=bound(mu)))
                if f not in FLUX:
                    continue
                counts=z[f"counts_{v}_{f}"][order].reshape(2,-1)
                scores=llr(counts,mu)
                fbp=z[f"fbp_{v}_{f}"][order]
                for t,slot in enumerate(order):
                    try:
                        cc=int(connected(fbp[t]>=.5,centers))
                    except ValueError:
                        cc=-1
                    cases.append(dict(**info,views=v,flux=f,slot=int(slot),truth=t,
                                      llr=scores[t],oracle=int(scores[t]>0),
                                      clean=int(connected(clean[t]>=.5,centers)),fbp=cc))
    return pairs,cases


def save(file,rows):
    with (OUT/file).open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=False)
    with np.load(BASE/"outputs/verify_v1/all_decisions.npz") as d:
        meta=d["metadata"]
        calls={(int(i),int(v),int(f),int(slot)):(int(t),int(row[0]>=.5))
               for (i,v,f,slot,t),row in zip(meta,d["features"])}
    keys=sorted(set(int(i) for i in meta[:,0]))
    assert len(keys)==40 and len(calls)==640
    pairs=[]; cases=[]
    with ProcessPoolExecutor(4) as pool:
        for group,obs in pool.map(process,[(k,k==keys[0]) for k in keys]):
            pairs.extend(group)
            for r in obs:
                t,r["cnn"]=calls.pop((r["key"],r["views"],r["flux"],r["slot"]))
                assert r["truth"]==t
                cases.append(r)
    assert not calls and len(pairs)==440 and len(cases)==640
    save("pair_rates.csv",pairs)
    save("observations.csv",cases)
    groups=[]
    for kind in ("original","fixed"):
        subset=[r for r in pairs if r[kind]]
        for field in ("all","views","width","flux","blur"):
            if kind=="fixed" and field=="flux":
                continue
            for value in sorted(set(r.get(field,"all") for r in subset)):
                rows=[r for r in subset if r.get(field,"all")==value]
                avg={k:np.mean([r[k] for r in rows]) for k in ("miss","false_alarm","error","upper")}
                groups.append(dict(kind=kind,field=field,value=value,pairs=len(rows),**avg))
    save("summary.csv",groups)
    for m in ("oracle","clean","fbp","cnn"):
        print(m,"miss, false alarm, unresolved",
              sum(r[m]==0 and r["truth"]==1 for r in cases),
              sum(r[m]==1 and r["truth"]==0 for r in cases),
              sum(r[m]<0 for r in cases))
    print(len(pairs)*2*DRAWS,"noise draws",len(cases),"saved observations")


if __name__=="__main__":
    main()
