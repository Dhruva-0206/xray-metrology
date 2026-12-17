"""Fixed-budget sensitivity study. Freeze decision thresholds before evaluation."""
import json
import sys
from hashlib import sha256

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from src.freeze import predict
from src.sensitivity_bank import OUT, SETS, frozen
from src.sensitivity_diagnosis import save, strata, diagnose

LOCK = OUT/"policy.json"
BLOCKS = {"basic":list(range(5)), "shape":list(range(14)),
          "count":[*range(5),*range(14,26)], "full":list(range(26))}
RATE = .125


def load(group):
    first,n = SETS[group]
    with np.load(OUT/f"{group}.npz") as z:
        np.testing.assert_array_equal(z["keys"],np.arange(first,first+n))
        x,y = z["X"],z["y"].astype(bool)
    if x.shape!=(n,4,26) or not np.isfinite(x).all():
        raise ValueError("Invalid features")
    np.testing.assert_array_equal(y.reshape(-1,2).sum(1),np.ones(2*n))
    return x.reshape(-1,26),y.ravel()


def fit_models():
    x,y = load("fit")
    return {name:GradientBoostingClassifier(n_estimators=120,max_depth=2,min_samples_leaf=24,
                                            learning_rate=.05,random_state=41904).fit(x[:,cols],y)
            for name,cols in BLOCKS.items()}


def scores(x,models):
    return {"frozen":predict(x[:,:3],frozen()["10"]),
            **{k:m.predict_proba(x[:,BLOCKS[k]])[:,1] for k,m in models.items()}}


def cutoff(negative,rate=RATE):
    # At most floor(n*rate) alarms. Never break score ties by row order.
    n = int(len(negative)*rate)
    return float(np.nextafter(np.sort(negative)[::-1][n],np.inf))


def protocol(models):
    x,y = load("calibration")
    values = scores(x,models)
    return dict(rate=RATE,features=BLOCKS,primary="full",
                scores=sha256(np.stack(list(values.values())).tobytes()).hexdigest(),
                thresholds={k:cutoff(p[~y]) for k,p in values.items()})


def outcomes(call,y):
    return np.stack((y&~call,~y&call),axis=1).astype(int).reshape(-1,4,2).sum(1)


def evaluate(models,lock):
    summary,subgroups,paired = [],[],[]
    for group in ("nominal","shift"):
        x,y = load(group)
        fields = strata(group,SETS[group][0],y.reshape(-1,4))
        values = scores(x,models)
        samples = np.random.default_rng(41905).integers(len(y)//4,size=(5000,len(y)//4))
        for mode in ("fixed","calibrated","roc"):
            calls = {}
            for name,p in values.items():
                t = .5 if mode=="fixed" else lock["thresholds"][name]
                if mode=="roc":
                    t = cutoff(p[~y])
                calls[name] = p>=t
                miss,alarm = outcomes(calls[name],y).sum(0)
                summary.append(dict(group=group,mode=mode,method=name,threshold=t,
                                    miss=miss,alarm=alarm,sensitivity=1-miss/y.sum(),
                                    specificity=1-alarm/(~y).sum(),auc=roc_auc_score(y,p),
                                    weighted=5*miss+alarm))
            if mode=="roc":
                continue
            subgroups.extend(dict(mode=mode,**r) for r in diagnose(group,y,fields,calls))
            diff = outcomes(calls["full"],y)-outcomes(calls["frozen"],y)
            costs = np.column_stack((diff,diff.sum(1),diff@[5,1]))
            ci = np.percentile(costs[samples].sum(1),[2.5,97.5],axis=0)
            for j,metric in enumerate(("miss","alarm","errors","weighted")):
                paired.append(dict(group=group,mode=mode,metric=metric,delta=costs[:,j].sum(),
                                   lo=ci[0,j],hi=ci[1,j]))
        np.savez(OUT/f"{group}_scores.npz",truth=y,**values)
    save(OUT/"summary.csv",summary)
    save(OUT/"subgroups.csv",subgroups)
    save(OUT/"paired.csv",paired)


def main():
    models = fit_models()
    lock = protocol(models)
    if sys.argv[1:]==["--lock"]:
        with LOCK.open("x") as f:
            json.dump(lock,f,indent=2)
        print(sha256(LOCK.read_bytes()).hexdigest())
    elif (len(sys.argv)==2 and sha256(LOCK.read_bytes()).hexdigest()==sys.argv[1]
          and lock==json.loads(LOCK.read_text())):
        evaluate(models,lock)
    else:
        raise ValueError("Lock first and verify digest and calibration scores")


if __name__=="__main__":
    main()
