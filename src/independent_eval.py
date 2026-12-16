"""One locked evaluation on independent test. No fitting or cutoff selection."""
import json
import numpy as np
from src.independent_prepare import SPLIT, OUT, locked, ARMS, SEEDS, ROOT, COLS
from src.freeze import predict
from src.matched_review import preference, TIE, QUOTAS
from src.calibration_lock import outcomes
from src.separability import auc
from src.refine import review_mass
from src.prevalence import RATES
from src.cost_audit import RATIOS
import csv


def save(name, rows):
    with (OUT/name).open("x",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def select(p,call,must,tie,quota=64):
    if np.any(must.sum(-1)>quota):
        raise ValueError("Mandatory reviews exceed capacity")
    loss = np.where(call,1-p,5*p)
    order = np.lexsort((np.broadcast_to(tie,p.shape),-loss,~must),axis=-1)
    mask = np.zeros_like(must)
    np.put_along_axis(mask,order[...,:quota],True,axis=-1)
    return mask


def paired(p,call,must,y,draws=5000):
    # Inputs have dimensions seed, method (fusion first), observation.
    rng = np.random.default_rng(26414)
    values = []
    for start in range(0,draws,50):
        n = min(50,draws-start)
        i = (16*rng.integers(40,size=(n,40,1))+np.arange(16)).reshape(n,640)
        s = rng.integers(5,size=(n,5,1,1))
        idx = (s,np.arange(2)[None,None,:,None],i[:,None,None,:])
        c = call[idx]
        d = select(p[idx],c,must[idx],TIE[i][:,None,None,:])
        t = y[i][:,None,None,:]
        counts = np.stack(((t & ~c & ~d).sum(-1),(~t & c & ~d).sum(-1)),-1).mean(1)
        values.append(counts[:,0]-counts[:,1])
    return np.percentile(np.concatenate(values),[2.5,97.5],axis=0)


def main():
    lock, cuts, keys = locked()
    assert (OUT/"verified").exists()
    assert json.loads((OUT/f"{SPLIT}_keys.json").read_text())==keys
    assert not (OUT/"predictions.npz").exists()
    fbp = np.load(OUT/"fbp.npy").reshape(640,2)
    cache = dict(keys=keys)
    predictions = {}
    for arm in ARMS:
        for seed in SEEDS:
            prefix = f"{seed}_{arm}"
            cost = np.load(OUT/f"{prefix}_costs.npy").reshape(640,2,12)
            ev = preference(cost)
            scores = np.load(OUT/f"{prefix}_strength.npy")
            x = np.column_stack((scores[:,:2],ev[:,1],ev[:,0]))
            assert x.shape==(640,4) and np.isfinite(x).all()
            models = dict(lock["models"][arm][str(seed)])
            if arm=="all":
                models["fbp_fixed"] = lock["fbp_fixed"]
            for name, model in models.items():
                data = fbp if name=="fbp_fixed" else x
                must = data[:,1]<.5
                p = predict(data[:,COLS.get(name,[0])],model)
                score = data[:,0] if name in ("fixed","fbp_fixed") else p
                call = score>=cuts[prefix][name]
                d = select(p,call,must,TIE)
                assert d.sum()==64 and d[must].all()
                predictions[arm,seed,name] = p,call,must,d,score
                cache[prefix+"_"+name] = np.stack((p,call,must,d,score))
    # All primary calls and review queues are determined before loading outcomes.
    truth = []
    for key in keys:
        with np.load(ROOT/SPLIT/f"{key:04}.npz") as z:
            assert sorted(z["bridge"].tolist())==[0,1]
            truth.extend(z["bridge"].tolist()*8)
    y = np.array(truth,bool)
    np.savez_compressed(OUT/"predictions.npz",truth=y,**cache)
    rows, scenarios, contrasts = [], [], []
    for (arm,seed,name),(p,c,m,d,score) in predictions.items():
        tag = dict(arm=arm,seed=seed,method=name)
        row = dict(**tag,mandatory=m.sum(),auc=auc(y[~m],score[~m]),coverage=(~d).mean(),
                   **outcomes(y,c,m))
        row.update({"auto_"+k:v for k,v in outcomes(y,c,d).items()})
        row["miss_fraction"] = row["misses"]/320
        rows.append(row)
        if name not in ("image","fusion"):
            continue
        for r in RATES:
            w = np.where(y,r,1000-r)
            for q in QUOTAS:
                for ratio in RATIOS:
                    mass = review_mass(w,p,c,m,r/1000,ratio,q,TIE)
                    misses,alarms = (w-mass)[y & ~c].sum()/32,(w-mass)[~y & c].sum()/32
                    if (r,q,ratio)==(500,64,5):
                        np.testing.assert_array_equal(mass,500*d)
                    scenarios.append(dict(**tag,rate=r/1000,quota=q,ratio=ratio,
                                          misses=misses,alarms=alarms,loss=ratio*misses+alarms))
    save("per_seed.csv",rows)
    save("scenarios.csv",scenarios)
    summary = []
    for arm,name in dict.fromkeys((r["arm"],r["method"]) for r in rows):
        group = [r for r in rows if r["arm"]==arm and r["method"]==name]
        summary.append(dict(arm=arm,method=name,**{k:np.mean([r[k] for r in group])
                            for k in group[0] if k not in ("arm","seed","method")}))
    save("summary.csv",summary)
    for arm in ARMS:
        methods = ("fusion","image")
        arrays = [np.array([[predictions[arm,s,name][j] for name in methods] for s in SEEDS])
                  for j in range(3)]
        lo,hi = paired(*arrays,y)
        for j,key in enumerate(("auto_misses","auto_alarms")):
            a,b = [next(r[key] for r in summary if r["arm"]==arm and r["method"]==name)
                   for name in methods]
            contrasts.append(dict(arm=arm,metric=key,delta=a-b,low=lo[j],high=hi[j]))
        print(arm,"superiority criteria met",bool(hi[0]<0 and hi[1]<=0),flush=True)
    save("paired.csv",contrasts)


if __name__=="__main__":
    main()
