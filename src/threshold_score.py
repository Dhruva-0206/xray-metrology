"""Calibrate cost cutoffs on calibration scenes, then score the test scenes once.

python -m src.threshold_score --lock      (calibration scenes only)
python -m src.threshold_score <lock hash> (test scenes)
"""
import json
import sys
from hashlib import sha256
import numpy as np
from scipy.special import logit

from src.acquisition_cost import HASH
from src.integrated import locked
from src.sensitivity_diagnosis import save
from src.threshold_bank import ARMS, MODEL, OUT, STAGES, validate

LOCK = OUT.parents[1]/"docs/threshold_lock.json"
MISS = 5
MARGIN = .05
EXTRA = {"scout":0,"concentrated":0,"repeat":10,"adaptive":10}
CONTRASTS = (("primary","scout","recalibrated","adaptive","recalibrated"),
             ("rule","scout","recalibrated","scout","locked"),
             ("practical","scout","recalibrated","adaptive","locked"),
             ("photons","concentrated","recalibrated","scout","recalibrated"),
             ("angles","adaptive","recalibrated","repeat","recalibrated"))


def load(stage,group):
    first,n = STAGES[stage][group]
    with np.load(OUT/f"{stage}_{group}.npz") as z:
        np.testing.assert_array_equal(z["keys"],np.arange(first,first+n))
        np.testing.assert_array_equal(z["arms"],ARMS)
        validate(z["paths"])
        y,s,w = z["y"].astype(bool),z["scores"],z["neck"]
    np.testing.assert_array_equal(y.sum(1),np.full(n,2))
    np.testing.assert_array_equal(y[:,:2],y[:,2:])
    if not np.isfinite(s).all():
        raise ValueError("Non-finite score")
    return y,s,w


def fit(scores,y):
    """Highest cutoff minimizing MISS*misses + alarms; calls are score >= cutoff."""
    order = np.argsort(-scores,kind="stable")
    s,t = scores[order],y[order]
    # Calling the top k positive: misses = positives beyond k, alarms = negatives within k.
    alarms = np.r_[0,np.cumsum(~t)]
    misses = t.sum()-np.r_[0,np.cumsum(t)]
    loss = MISS*misses+alarms
    valid = np.r_[True,s[1:]!=s[:-1],True]  # cut only between distinct scores
    k = int(np.flatnonzero(valid)[np.argmin(np.where(valid,loss,np.inf)[valid])])
    return float(np.inf) if k==0 else float(s[k-1])


def lock():
    data = [load("calibration",g) for g in ("nominal","shift")]
    y = np.concatenate([d[0].ravel() for d in data])
    record = dict(miss_cost=MISS,margin=MARGIN,source=HASH,cutoffs={})
    digest = sha256()
    for i,arm in enumerate(ARMS):
        s = np.concatenate([d[1][:,:,i].ravel() for d in data])
        digest.update(s.tobytes())
        record["cutoffs"][arm] = fit(s,y)
    record["calibration_scores"] = digest.hexdigest()
    with LOCK.open("x") as f:
        json.dump(record,f,indent=2)
    print(sha256(LOCK.read_bytes()).hexdigest())


def cutoffs(expected):
    if sha256(LOCK.read_bytes()).hexdigest()!=expected:
        raise ValueError("Wrong threshold lock")
    record = json.loads(LOCK.read_text())
    _,v3 = locked(HASH)
    return {"recalibrated":record["cutoffs"],
            "locked":{a:float(logit(v3["thresholds"][MODEL[a]])) for a in ARMS}}


def interval(d,rng):
    """Equal-domain pooled mean and percentile interval; d is (domains, scenes)."""
    n = d.shape[1]
    w = rng.multinomial(n,np.ones(n)/n,size=(len(d),5000))
    boots = np.einsum("dbs,ds->db",w,d)/n
    return d.mean(),*np.percentile(boots.mean(0),[2.5,97.5])


def main(expected):
    rules = cutoffs(expected)
    summary,paired,loss = [],[],{}
    for group in ("nominal","shift"):
        y,s,w = load("test",group)
        for rule,cut in rules.items():
            for i,arm in enumerate(ARMS):
                calls = s[:,:,i]>=cut[arm]
                miss,alarm = y&~calls,~y&calls
                loss[group,arm,rule] = (MISS*miss+alarm).mean(1)
                for label,sl in (("all",slice(None)),("2000",slice(0,2)),("20000",slice(2,4))):
                    m,a,yy = miss[:,sl],alarm[:,sl],y[:,sl]
                    summary.append(dict(domain=group,arm=arm,rule=rule,flux=label,cases=yy.size,
                                        misses=int(m.sum()),alarms=int(a.sum()),
                                        sensitivity=1-m.sum()/yy.sum(),specificity=1-a.sum()/(~yy).sum(),
                                        loss=(MISS*m+a).mean(),
                                        loss_views=(MISS*m+a).mean()+.01*EXTRA[arm],
                                        thin_found=int((~m&yy)[w==.5].sum()),thin=int(yy[w==.5].sum())))
    rng = np.random.default_rng(121903)
    for name,a,ra,b,rb in CONTRASTS:
        d = np.stack([loss[g,a,ra]-loss[g,b,rb] for g in ("nominal","shift")])
        for label,sl in (("nominal",slice(0,1)),("shift",slice(1,2)),("pooled",slice(None))):
            mean,lo,hi = interval(d[sl],rng)
            paired.append(dict(contrast=name,domain=label,a=f"{a}_{ra}",b=f"{b}_{rb}",
                               delta=mean,lo=lo,hi=hi))
    save(OUT/"summary.csv",summary)
    save(OUT/"paired.csv",paired)
    for r in paired:
        if r["domain"]=="pooled":
            print(r["contrast"],round(r["delta"],4),[round(r["lo"],4),round(r["hi"],4)])


if __name__=="__main__":
    lock() if sys.argv[1]=="--lock" else main(sys.argv[1])
