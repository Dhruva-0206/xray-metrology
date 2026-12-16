"""15-view evidence models with disjoint fitting, calibration and evaluation."""
import csv
import json
import numpy as np
from scipy.special import logit
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from src.interpret_features import OUT, FIRST, ARMS, N
from src.interpret_bank import split
from src.freeze import fit, predict
from src.separability import auc
from src.independent_eval import select

CORE = ["image","mix","corrected","ensemble_mean","gap","flux"]
UNC = ["image_sd","center_sd","gap_sd","weak","patch_sd","bias","bias_sd",
       "view_sd","vote_share","residual","mismatch"]
MODELS = dict(image=["image"],mixture=["image","mix"],side_corrected=["image","corrected"],
              tree_basic=CORE,tree_uncertain=CORE+UNC)
TIE = np.random.default_rng(31707).permutation(640)


def dataset():
    with (OUT/"features.csv").open() as f:
        rows = list(csv.DictReader(f))
    manifest = json.loads((OUT/"manifest.json").read_text())
    assert len(manifest)==N
    for i,r in enumerate(manifest):
        assert r["key"]==FIRST+i and r["split"]==split(i) and sorted(r["labels"])==[0,1]
    y = np.array([v for r in manifest for v in r["labels"]*2],bool)
    blocks = []
    for arm in ARMS:
        part = [r for r in rows if r["arm"]==arm]
        idx = np.arange(0 if arm=="nominal" else 1280,N*4)
        assert len(part)==len(idx)
        assert all((int(r["key"]),int(r["slot"]),int(r["flux"]))==
                   (FIRST+i//4,i%2,2000 if i%4<2 else 20000) for r,i in zip(part,idx))
        blocks.extend(part)
    x = np.array([[float(r[c]) for c in CORE+UNC] for r in blocks])
    assert np.isfinite(x).all()
    return x,y


def tree():
    return GradientBoostingClassifier(n_estimators=80,max_depth=2,min_samples_leaf=20,
                                      learning_rate=.05,random_state=31708)


def calibrate(raw,y,store=None):
    logits = logit(np.clip(raw,1e-6,1-1e-6)).reshape(-1,1)
    scaler = LogisticRegression(C=1.).fit(logits[960:1280],y[960:1280])
    if store is not None:
        store.append(scaler)
    return scaler.predict_proba(logits)[:,1]


def train(x,y,bundle=None):
    probs = {}
    valid = np.arange(1280)<960
    for name,keys in MODELS.items():
        a = x[:,[(CORE+UNC).index(k) for k in keys]]
        if name.startswith("tree"):
            trained = tree().fit(a[:960],y[:960])
            raw = trained.predict_proba(a)[:,1]
        else:
            raw = predict(a,fit(a[:1280],y[:1280],valid))
        if name=="tree_uncertain":
            full_raw = raw.copy()
        stored = []
        probs[name] = calibrate(raw,y,stored)[1280:]
        if bundle is not None and name.startswith("tree"):
            bundle[name] = (trained,stored[0])
    # Auxiliary error model learns from predictions on held-out training groups.
    oof = np.empty(960)
    groups = np.arange(960)//4
    for tr,va in GroupKFold(5,shuffle=True,random_state=31709).split(x[:960],groups=groups):
        assert set(groups[tr]).isdisjoint(groups[va])
        oof[va] = tree().fit(x[tr],y[tr]).predict_proba(x[va])[:,1]
    full_raw[:960] = oof
    oof = calibrate(full_raw,y)[:960]
    def reliability(a,p):
        return np.column_stack((abs(p-.5),p>=.5,a[:,len(CORE):]))
    error = tree().fit(reliability(x[:960],oof),(oof>=.5)!=y[:960])
    q = probs["tree_uncertain"]
    # Transfer the out-of-fold error score without observing evaluation labels.
    err = error.predict_proba(reliability(x[1280:],q))[:,1]
    if bundle is not None:
        bundle["review"] = error
    return probs,err


def review(p,y,tie,err=None):
    call = p>=.5
    # Convert error estimate to bridge probability conditional on the existing call.
    risk = p if err is None else np.where(call,1-err,err)
    d = select(risk,call,np.zeros_like(call),tie,64)
    assert (d.sum(-1)==64).all()
    m = (y & ~call & ~d).sum(-1)
    a = (~y & call & ~d).sum(-1)
    return np.stack((m,a,5*m+a),axis=-1)


def write(name,rows):
    with (OUT/name).open("x",newline="") as f:
        wr = csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)


def main():
    x,y = dataset()
    probs,err = train(x,y[:1280])
    y = y[1280:]
    assert len(y)==640 and y.sum()==320
    np.savez_compressed(OUT/"predictions.npz",**probs,error=err,truth=y)
    summary,paired = [],[]
    for j,arm in enumerate(ARMS):
        sl = slice(640*j,640*(j+1))
        point,boot = {},{}
        for name,values in {**probs,"learned_review":probs["tree_uncertain"]}.items():
            p = values[sl]
            e = err[sl] if name=="learned_review" else None
            call = p>=.5
            v = review(p,y,TIE,e)
            point[name] = v
            summary.append(dict(arm=arm,method=name,auc=auc(y,p),brier=np.mean((p-y)**2),
                                initial_misses=int((~call & y).sum()),initial_alarms=int((call & ~y).sum()),
                                misses=v[0],alarms=v[1],loss=v[2]))
            rng = np.random.default_rng(31710)
            chunks = []
            for _ in range(50):
                idx = (4*rng.integers(160,size=(100,160,1))+np.arange(4)).reshape(100,640)
                chunks.append(review(p[idx],y[idx],TIE[idx],None if e is None else e[idx]))
            boot[name] = np.concatenate(chunks)
        for name,ref in [("tree_uncertain","mixture"),("tree_uncertain","tree_basic"),
                         ("learned_review","tree_uncertain"),("side_corrected","mixture"),
                         ("tree_uncertain","image")]:
            lo,hi = np.percentile(boot[name]-boot[ref],[2.5,97.5],axis=0)
            for k,metric in enumerate(("misses","alarms","loss")):
                paired.append(dict(arm=arm,method=name,vs=ref,metric=metric,
                                   delta=point[name][k]-point[ref][k],low=lo[k],high=hi[k]))
        print(arm,"completed",flush=True)
    write("summary.csv",summary)
    write("paired.csv",paired)


if __name__=="__main__":
    main()
