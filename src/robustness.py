"""Paired exploration of seed and scene variability for V2."""
import csv
import json
import numpy as np
from src.connection_scores import OUT, RUNS, MODELS

SEEDS=tuple(range(42,47))
NAMES=("fbp","gaussian",*MODELS)


def boundary(neg,rate):
    """Threshold and fractional tie weight for descriptive ROC interpolation."""
    target=rate*len(neg)
    threshold=np.sort(neg)[::-1][int(target)]
    fraction=(target-np.count_nonzero(neg>threshold))/np.count_nonzero(neg==threshold)
    return threshold,fraction


def evaluate(d,t,q):
    # Weighted ROC ties, forced ranking only. Report the separate review count.
    y=d[:,4]
    score=d[:,5]
    pred=(score>t).astype(float)+q*(score==t)
    misses=((1-pred)*(y==1)).sum()
    reviews=(d[:,6]<t)
    return dict(cut=t,tie=q,forced_misses=misses,alarms=(pred*(y==0)).sum(),
                missing_seed=reviews.sum(),bridge_reviews=(reviews & (y==1)).sum(),
                auto_misses=misses-(reviews & (y==1)).sum())


def matrix(d,y):
    a=d[d[:,4]==y]
    assert len(a)==320
    assert (a[:,0].reshape(40,8)==a[::8,0,None]).all()
    return a[:,5].reshape(40,8)


def boot(d,scene,seed,rate):
    """Resample whole twins, recomputing the matched FPR cutoff every draw."""
    # d has shape seed x 2 x scene x condition
    neg=d[seed[:,:,None],0,scene[:,None,:]].reshape(len(scene),5,-1)
    pos=d[seed[:,:,None],1,scene[:,None,:]].reshape(len(scene),5,-1)
    rank=int(rate*neg.shape[-1])
    t=np.partition(neg,-rank-1,axis=-1)[:,:,-rank-1,None]
    q=(rank-(neg>t).sum(-1))/(neg==t).sum(-1)
    hits=(pos>t).sum(-1)+q*(pos==t).sum(-1)
    return 100*(1-hits.mean(1)/pos.shape[-1])


def write(file,rows):
    with (OUT/file).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    curves=[]; outcomes=[]; arrays={m:[] for m in NAMES}
    with np.load(OUT/"42.npz") as base:
        controls={k:base[k] for k in base.files}
    for seed in SEEDS:
        folder=RUNS/str(seed)
        run=json.loads((folder/"run.json").read_text())
        assert run["seed"]==seed and "end" in run
        assert not set(run["train"])&set(run["validation"])
        with (folder/"history.csv").open() as f:
            hist=list(csv.DictReader(f))
        for m in MODELS:
            vals=np.array([float(r["validation_l1"]) for r in hist if r["model"]==m])
            assert len(vals)==8 and np.isfinite(vals).all()
            curves.append(dict(seed=seed,model=m,best_epoch=1+int(vals.argmin()),
                               best=vals.min(),first=vals[0],last=vals[-1],
                               early_mean=vals[:4].mean(),late_mean=vals[4:].mean()))
        with np.load(OUT/f"{seed}.npz") as z:
            for m in NAMES:
                source=z if m in MODELS else controls
                tr=source["train_"+m]
                val=source["validation_"+m]
                for s,a in (("train",tr),("validation",val)):
                    np.testing.assert_array_equal(a[:,:5],controls[s+"_fbp"][:,:5])
                arrays[m].append(np.stack([matrix(val,0),matrix(val,1)]))
                if seed!=42 and m not in MODELS:
                    continue
                rules=[("fixed",.5,1.)]
                for r in (.10,.20,.25):
                    rules.append((f"roc{int(100*r)}",*boundary(val[val[:,4]==0,5],r)))
                t,_=boundary(tr[tr[:,4]==0,5],.25)
                rules.append(("train25",np.nextafter(t,np.inf),1.))
                for rule,t,q in rules:
                    result=evaluate(val,t,q)
                    if rule.startswith("roc"):
                        assert abs(result["alarms"]-3.2*int(rule[3:]))<1e-6
                    outcomes.append(dict(method=m,seed=seed if m in MODELS else "fixed",
                                         rule=rule,**result))
    write("convergence.csv",curves)
    write("operating_points.csv",outcomes)
    rng=np.random.default_rng(26404)
    draws={m:[] for m in NAMES}
    for _ in range(100):
        scene=rng.integers(0,40,(100,40))
        seed=rng.integers(0,5,(100,5))
        for m in NAMES:
            draws[m].extend(boot(np.asarray(arrays[m]),scene,seed,.25))
    summary=[]
    for m in NAMES:
        row=dict(method=m)
        for rule in ("fixed","roc10","roc20","roc25","train25"):
            subset=[a for a in outcomes if a["method"]==m and a["rule"]==rule]
            values=np.array([x["forced_misses"] for x in subset])/3.2
            row[rule]=values.mean()
            if rule=="roc25":
                row["sd_pp"]=values.std(ddof=1) if len(values)>1 else 0
                row["min_pp"]=values.min()
                row["max_pp"]=values.max()
                row["delta_pp"]=values.mean()-summary[0]["roc25"] if summary else 0
                row["lo"],row["hi"]=np.percentile(np.subtract(draws[m],draws["fbp"]),[2.5,97.5])
            if rule=="train25":
                row["observed_fpr"]=np.mean([x["alarms"] for x in subset])/3.2
        summary.append(row)
    write("summary.csv",summary)
    print("Validated",len(curves),"histories and",len(outcomes),"operating points")


if __name__=="__main__":
    main()
