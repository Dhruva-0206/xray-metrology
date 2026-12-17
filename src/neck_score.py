"""Paired hard-negative ablation and locked operating points."""
import json
import sys
from hashlib import sha256

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

from src.acquisition_cost import HASH
from src.integrated import locked
from src.material_score import estimate, wins
from src.neck_bank import OUT, SETS, NAMES
from src.sensitivity_diagnosis import save

LOCK = OUT/"neck.json"
BUNDLE = OUT/"detectors.joblib"
POS = np.array([False,True,False,False,True])
ARMS = {"base":(26,False),"topology":(47,False),"hard":(26,True),"combined":(47,True)}
TARGET = .8


def data(group):
    first,n = SETS[group]
    with np.load(OUT/f"{group}.npz") as z:
        x = z["X"]
        np.testing.assert_array_equal(z["keys"],np.arange(first,first+n))
    if x.shape!=(n,2,5,47) or not np.isfinite(x).all():
        raise ValueError("Unexpected features")
    return x


def threshold(positive):
    q = np.asarray(positive).ravel()
    return float(np.sort(q)[-int(np.ceil(TARGET*len(q)))])


def training(x,cols,hard):
    use = np.array([True,True,hard,True,True])
    X = x[:,:,use,:cols].reshape(-1,cols)
    y = np.tile(POS[use],x.shape[0]*2)
    weights = .5/np.where(y,y.mean(),1-y.mean())
    return X,y,weights


def scores(models,x):
    return {name:model.predict_proba(x[...,:model.n_features_in_].reshape(-1,model.n_features_in_))[:,1]
            .reshape(x.shape[:-1]) for name,model in models.items()}


def train():
    if LOCK.exists() or BUNDLE.exists():
        raise FileExistsError("Protect existing fit")
    old,record = locked(HASH)
    models = {"frozen":old[0]}
    x = data("fit")
    for name,(cols,hard) in ARMS.items():
        X,y,w = training(x,cols,hard)
        clf = GradientBoostingClassifier(n_estimators=120,max_depth=2,min_samples_leaf=24,
                                         learning_rate=.05,random_state=41904)
        models[name] = clf.fit(X,y,sample_weight=w)
    calibration = scores(models,data("calibration"))
    cuts = {k:threshold(p[...,POS]) for k,p in calibration.items()}
    joblib.dump(models,BUNDLE)
    lock = dict(target=TARGET,old_threshold=record["thresholds"][0],thresholds=cuts,
                model_hash=sha256(BUNDLE.read_bytes()).hexdigest(),
                calibration_hash=sha256(np.stack(list(calibration.values())).tobytes()).hexdigest())
    with LOCK.open("x") as f:
        json.dump(lock,f,indent=2)
    print(sha256(LOCK.read_bytes()).hexdigest())


def load_models(expected):
    raw = LOCK.read_bytes()
    if sha256(raw).hexdigest()!=expected:
        raise ValueError("Policy changed")
    lock = json.loads(raw)
    if sha256(BUNDLE.read_bytes()).hexdigest()!=lock["model_hash"]:
        raise ValueError("Bundle changed")
    models = joblib.load(BUNDLE)
    cal = scores(models,data("calibration"))
    if sha256(np.stack(list(cal.values())).tobytes()).hexdigest()!=lock["calibration_hash"]:
        raise ValueError("Calibration changed")
    return models,lock


def metrics(p,t):
    hit = (p>=t).astype(float)
    return dict(sensitivity=hit[...,POS].mean(-1),**{name:hit[...,j] for j,name in enumerate(NAMES)},
                win=wins(p[...,1],p[...,2]))


def evaluate(expected):
    models,lock = load_models(expected)
    banks = [scores(models,data(g)) for g in ("nominal","shift")]
    values = {k:np.stack([bank[k] for bank in banks]) for k in models}
    np.savez(OUT/"scores.npz",**values)
    values["original"] = values["frozen"]
    cuts = dict(lock["thresholds"],original=lock["old_threshold"])
    rng = np.random.default_rng(91902)
    size = values["frozen"].shape[1]
    weights = rng.multinomial(size,np.ones(size)/size,size=(2,5000)).astype(float)
    summary,paired,strata = [],[],[]
    for group,sl in (("nominal",slice(0,1)),("shift",slice(1,2)),("pooled",slice(None))):
        for mode in ("locked","roc"):
            results = {}
            for name,full in values.items():
                if mode=="roc" and name=="original":
                    continue
                p = full[sl]
                t = cuts[name] if mode=="locked" else threshold(p[...,POS])
                row = metrics(p,t)
                results[name] = row
                summary.append(dict(group=group,mode=mode,method=name,threshold=t,
                                    **{k:v.mean() for k,v in row.items()}))
                if mode=="locked":
                    for field,labels in (("width",(.5,1,2,3,5)),("flux",(2000,20000))):
                        for j,label in enumerate(labels):
                            subset = {k:(v[:,j::5,:] if field=="width" else v[:,:,j])
                                      for k,v in row.items()}
                            strata.append(dict(group=group,method=name,field=field,value=label,
                                               **{k:v.mean() for k,v in subset.items()}))
            for ref in ("frozen","base","topology","hard"):
                for k,v in results["combined"].items():
                    paired.append(dict(group=group,mode=mode,reference=ref,metric=k,
                                       **estimate(v-results[ref][k],weights[sl])))
    save(OUT/"summary.csv",summary)
    save(OUT/"contrasts.csv",paired)
    save(OUT/"strata.csv",strata)
    print(next(r for r in paired if r["group"]=="pooled" and r["metric"]=="cut"))


if __name__=="__main__":
    if sys.argv[1:]==["--train"]:
        train()
    elif len(sys.argv)==2:
        evaluate(sys.argv[1])
    else:
        raise SystemExit("Use --train first and then pass the lock digest.")
