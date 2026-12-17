"""Confirmatory holdout for the domain-randomised patch classifier.

python -m src.final_score --lock       train on final_train, cut on each condition's calibration set
python -m src.final_score <lock hash>  score every test set once
"""
import json
import sys
from hashlib import sha256
import numpy as np

from src.connect_train import fit, inputs, network, predict
from src.sensitivity_diagnosis import save
from src.varied_bank import CONDITIONS, CUTS, HELD, OUT, POS, TRAIN

LOCK = OUT.parents[1]/"docs/final_lock.json"
NECK = "2a7428786ee80b1bec719512eaab85927fbaf452663dbcea3fafa7d2c34e92ee"
SEEDS = (0,1,2)
METHODS = ("patch","combined","refit","v3")
REFERENCES = ("combined","refit","v3")
GROUPS = {"held":list(HELD),"varied":[5,6,7,8],"central":[2],"open":[0],"flank":[3]}


def load(name):
    with np.load(OUT/f"{name}.npz") as z:
        return {k:z[k] for k in z.files}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def threshold(positive,target=.8):
    q = np.sort(np.asarray(positive).ravel())
    return float(q[-int(np.ceil(target*len(q)))])


def score_all(models,d):
    from src.neck_score import scores
    old = scores(models["neck"],d["neck"])
    shape = d["patches"].shape[:3]
    x = inputs(d["patches"],[0,1])
    patch = np.mean([predict(m,x) for m in models["cnn"]],axis=0).reshape(shape)
    refit = models["refit"].predict_proba(d["neck"].reshape(-1,47))[:,1].reshape(shape)
    return {"patch":patch,"combined":old["combined"],"refit":refit,"v3":old["frozen"]}


def build():
    import joblib
    import torch
    from sklearn.ensemble import GradientBoostingClassifier
    from src.neck_score import load_models
    torch.set_num_threads(8)
    train = load("final_train")
    y = np.tile(POS[TRAIN],train["patches"].shape[0]*2)
    x = inputs(train["patches"][:,:,TRAIN],[0,1])
    cnn = []
    for s in SEEDS:
        path = OUT/f"final_seed{s}.pt"
        if path.exists():
            raise FileExistsError(path)
        m = fit(x,y,seed=s)
        torch.save(m.state_dict(),path)
        cnn.append(m)
    del x
    X = train["neck"][:,:,TRAIN].reshape(-1,47)
    w = .5/np.where(y,y.mean(),1-y.mean())
    refit = GradientBoostingClassifier(n_estimators=120,max_depth=2,min_samples_leaf=24,
                                       learning_rate=.05,random_state=41904).fit(X,y,sample_weight=w)
    joblib.dump(refit,OUT/"final_refit.joblib")
    return {"cnn":cnn,"neck":load_models(NECK)[0],"refit":refit}


def restore():
    import joblib
    import torch
    from src.neck_score import load_models
    lock = json.loads(LOCK.read_text())
    for name,h in lock["files"].items():
        if digest(OUT/name)!=h:
            raise ValueError("Changed "+name)
    cnn = []
    for s in SEEDS:
        m = network(3)
        m.load_state_dict(torch.load(OUT/f"final_seed{s}.pt"))
        m.eval()
        cnn.append(m)
    return {"cnn":cnn,"neck":load_models(NECK)[0],"refit":joblib.load(OUT/"final_refit.joblib")},lock


def calibration_digest(cal):
    return sha256(np.concatenate([cal[c][m].ravel() for c in CONDITIONS for m in METHODS]).tobytes()).hexdigest()


def lock():
    models = build()
    cal = {c:score_all(models,load("cal_"+c)) for c in CONDITIONS}
    record = dict(target=.8,neck_policy=NECK,
                  cutoffs={c:{m:threshold(v[...,POS]) for m,v in cal[c].items()} for c in CONDITIONS},
                  calibration_scores=calibration_digest(cal),
                  files={p.name:digest(p) for p in sorted(OUT.glob("final_seed*.pt"))+[OUT/"final_refit.joblib"]})
    with LOCK.open("x") as f:
        json.dump(record,f,indent=2)
    print(sha256(LOCK.read_bytes()).hexdigest())


def interval(d,rng):
    """d: list over conditions of per-scene differences. Equal condition weights."""
    boots = np.stack([rng.choice(x,size=(5000,len(x))).mean(1) for x in d])
    return np.mean([x.mean() for x in d]),*np.percentile(boots.mean(0),[2.5,97.5])


def main(expected):
    import torch
    torch.set_num_threads(8)
    if digest(LOCK)!=expected:
        raise ValueError("Wrong final lock")
    models,record = restore()
    cal = {c:score_all(models,load("cal_"+c)) for c in CONDITIONS}
    if calibration_digest(cal)!=record["calibration_scores"]:
        raise ValueError("Calibration scores changed")
    summary,per = [],{}
    for c in CONDITIONS:
        d = load("test_"+c)
        ideal = d["llr"][...,0]>d["llr"][...,1]
        for m,s in score_all(models,d).items():
            for rule,cut in (("own",record["cutoffs"][c][m]),("standard",record["cutoffs"]["standard"][m])):
                hit = s>=cut
                row = dict(condition=c,method=m,rule=rule,scenes=len(s),sensitivity=hit[...,POS].mean())
                per[c,m,rule,"sensitivity"] = hit[...,POS].mean((1,2))
                for g,idx in GROUPS.items():
                    row[g] = hit[...,idx].mean()
                    per[c,m,rule,g] = hit[...,idx].mean((1,2))
                for g in ("held","central"):
                    cols = [list(CUTS).index(j) for j in GROUPS[g]]
                    rank = np.mean([(s[...,1]>s[...,j])+.5*(s[...,1]==s[...,j]) for j in GROUPS[g]],axis=0)
                    row[g+"_2afc"] = rank.mean()
                    row[g+"_ideal"] = ideal[...,cols].mean()
                summary.append(row)
    rng = np.random.default_rng(160905)
    paired = []
    for rule in ("own","standard"):
        for metric in ("held","sensitivity","central","varied","open","flank"):
            for ref in REFERENCES:
                for label,conds in [("pooled",CONDITIONS)]+[(c,(c,)) for c in CONDITIONS]:
                    d = [per[c,"patch",rule,metric]-per[c,ref,rule,metric] for c in conds]
                    mean,lo,hi = interval(d,rng)
                    paired.append(dict(rule=rule,metric=metric,reference=ref,condition=label,
                                       delta=mean,lo=lo,hi=hi))
    save(OUT/"final_summary.csv",summary)
    save(OUT/"final_paired.csv",paired)
    for r in paired:
        if r["condition"]=="pooled" and r["reference"]=="combined" and r["rule"]=="own":
            print(r["metric"],round(r["delta"],4),[round(r["lo"],4),round(r["hi"],4)])


if __name__=="__main__":
    lock() if sys.argv[1]=="--lock" else main(sys.argv[1])
