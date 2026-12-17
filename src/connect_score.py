"""Train, lock and evaluate the canonical-patch connectivity classifier.

python -m src.connect_score --lock      train on 'train', cut on 'calibration'
python -m src.connect_score <lock hash> score the four test sets once
"""
import json
import sys
from hashlib import sha256
import numpy as np

from src.connect_bank import OUT
from src.connect_train import CHANNELS, NECK, POS, fit, inputs, load, network, predict
from src.sensitivity_diagnosis import save

LOCK = OUT.parents[1]/"docs/connect_lock.json"
SEEDS = (0,1,2)
TESTS = {"central":("central_nominal","central_shift"),"unseen":("unseen_nominal","unseen_shift")}
UNSEEN = slice(7,15)   # offset, oblique, wave and double slits, both compensation modes
CENTRE = 2
CONNECTED = [1,4]   # bridge and shaved in both variant layouts


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def threshold(positive,target=.8):
    q = np.sort(np.asarray(positive).ravel())
    return float(q[-int(np.ceil(target*len(q)))])


def score_all(models,d):
    """Scores (scene, flux, variant) for each method."""
    import torch
    from src.neck_score import scores
    old = scores(models["neck"],d["neck"])
    x = inputs(d["patches"],CHANNELS["both"])
    cnn = np.mean([predict(m,x) for m in models["cnn"]],axis=0).reshape(d["patches"].shape[:3])
    refit = models["refit"].predict_proba(d["neck"].reshape(-1,47))[:,1].reshape(d["neck"].shape[:3])
    return {"patch":cnn,"combined":old["combined"],"refit":refit,"v3":old["frozen"]}


def build():
    import joblib
    import torch
    from sklearn.ensemble import GradientBoostingClassifier
    from src.neck_score import load_models, training
    torch.set_num_threads(8)
    neck,_ = load_models(NECK)
    train = load("train")
    y = np.tile(POS,train["patches"].shape[0]*2)
    cnn = []
    for s in SEEDS:
        path = OUT/f"cnn_seed{s}.pt"
        if path.exists():
            raise FileExistsError(path)
        m = fit(inputs(train["patches"],CHANNELS["both"]),y,seed=s)
        torch.save(m.state_dict(),path)
        cnn.append(m)
    X,Y,W = training(train["neck"],47,True)
    refit = GradientBoostingClassifier(n_estimators=120,max_depth=2,min_samples_leaf=24,
                                       learning_rate=.05,random_state=41904).fit(X,Y,sample_weight=W)
    joblib.dump(refit,OUT/"refit.joblib")
    return {"cnn":cnn,"neck":neck,"refit":refit}


def restore():
    import joblib
    import torch
    from src.neck_score import load_models
    lock = json.loads(LOCK.read_text())
    cnn = []
    for s in SEEDS:
        path = OUT/f"cnn_seed{s}.pt"
        if digest(path)!=lock["files"][path.name]:
            raise ValueError("Changed "+path.name)
        m = network(len(CHANNELS["both"])+1)
        m.load_state_dict(torch.load(path))
        m.eval()
        cnn.append(m)
    if digest(OUT/"refit.joblib")!=lock["files"]["refit.joblib"]:
        raise ValueError("Changed refit")
    return {"cnn":cnn,"neck":load_models(NECK)[0],"refit":joblib.load(OUT/"refit.joblib")},lock


def lock():
    models = build()
    s = score_all(models,load("calibration"))
    record = dict(target=.8,neck_policy=NECK,
                  cutoffs={k:threshold(v[...,POS]) for k,v in s.items()},
                  calibration_scores=sha256(np.stack(list(s.values())).tobytes()).hexdigest(),
                  files={p.name:digest(p) for p in sorted(OUT.glob("*.pt"))+[OUT/"refit.joblib"]})
    with LOCK.open("x") as f:
        json.dump(record,f,indent=2)
    print(sha256(LOCK.read_bytes()).hexdigest())


def interval(d,rng):
    n = d.shape[1]
    w = rng.multinomial(n,np.ones(n)/n,size=(len(d),5000))
    boots = np.einsum("dbs,ds->db",w,d)/n
    return d.mean(),*np.percentile(boots.mean(0),[2.5,97.5])


def main(expected):
    import torch
    torch.set_num_threads(8)
    if digest(LOCK)!=expected:
        raise ValueError("Wrong connectivity lock")
    models,record = restore()
    cal = score_all(models,load("calibration"))
    if sha256(np.stack(list(cal.values())).tobytes()).hexdigest()!=record["calibration_scores"]:
        raise ValueError("Calibration scores changed")
    cut = record["cutoffs"]
    summary,paired,strata = [],[],[]
    per = {}
    for family,names in TESTS.items():
        for name in names:
            d = load(name)
            domain = name.split("_")[1]
            width = d["meta"][:,1]
            for method,s in score_all(models,d).items():
                hit = s>=cut[method]
                sens = hit[...,CONNECTED].mean((1,2))
                rank = ((s[...,1]>s[...,CENTRE])+.5*(s[...,1]==s[...,CENTRE])).mean(1)
                row = dict(family=family,domain=domain,method=method,scenes=len(s),
                           sensitivity=sens.mean(),open=hit[...,0].mean(),central_cut=hit[...,CENTRE].mean(),
                           flank=hit[...,3].mean(),rank=rank.mean(),unseen="")
                per[family,domain,method,"sensitivity"] = sens
                per[family,domain,method,"central_cut"] = hit[...,CENTRE].mean(1)
                if family=="unseen":
                    fp = hit[...,UNSEEN].mean((1,2))
                    row["unseen"] = fp.mean()
                    per[family,domain,method,"unseen"] = fp
                    for j,label in enumerate(d_names(),7):
                        strata.append(dict(domain=domain,method=method,field="shape",value=label,
                                           rate=hit[...,j].mean()))
                for w in np.unique(width):
                    sel = width==w
                    strata.append(dict(family=family,domain=domain,method=method,field="width",value=w,
                                       rate=hit[sel][...,CONNECTED].mean()))
                for f,flux in enumerate((2000,20000)):
                    strata.append(dict(family=family,domain=domain,method=method,field="flux",value=flux,
                                       rate=hit[:,f][...,CONNECTED].mean()))
                summary.append(row)
    rng = np.random.default_rng(140903)
    for family,metric in (("unseen","unseen"),("unseen","sensitivity"),("central","central_cut"),
                          ("central","sensitivity"),("unseen","central_cut")):
        for ref in ("combined","refit","v3"):
            d = np.stack([per[family,dom,"patch",metric]-per[family,dom,ref,metric] for dom in ("nominal","shift")])
            for label,sl in (("nominal",slice(0,1)),("shift",slice(1,2)),("pooled",slice(None))):
                mean,lo,hi = interval(d[sl],rng)
                paired.append(dict(family=family,metric=metric,reference=ref,domain=label,
                                   delta=mean,lo=lo,hi=hi))
    save(OUT/"summary.csv",summary)
    save(OUT/"paired.csv",paired)
    save(OUT/"strata.csv",[{**dict(family="unseen"),**r} if "family" not in r else r for r in strata])
    for r in paired:
        if r["domain"]=="pooled" and r["reference"]=="combined":
            print(r["family"],r["metric"],round(r["delta"],4),[round(r["lo"],4),round(r["hi"],4)])


def d_names():
    return [f"{a}_{b}" for a in ("offset","oblique","wave","double") for b in ("local","flank")]


if __name__=="__main__":
    lock() if sys.argv[1]=="--lock" else main(sys.argv[1])
