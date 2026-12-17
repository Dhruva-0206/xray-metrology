"""Temperature calibration and paired stopping evaluation on disjoint scenes."""
import csv
import json
import sys
from hashlib import sha256

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

from src.adaptive import BUDGETS, VISIBLE
from src.stopping_bank import ARMS, GROUPS, HASH, OUT, frozen

LEVELS = (.90,.95,.99)
LOCK = OUT/"temperatures.json"


def logits(group):
    first,n = GROUPS[group]
    with np.load(OUT/f"{group}.npz") as z:
        x,y = z["paths"],z["labels"].astype(bool)
        np.testing.assert_array_equal(z["keys"],np.arange(first,first+n))
    if x.shape!=(n,4,len(ARMS),22) or not np.isfinite(x).all():
        raise ValueError("Invalid trajectories")
    angles = x[...,12:]
    if (np.isin(angles,VISIBLE).any() or (np.diff(np.sort(angles),axis=-1)==0).any()
            or angles.min()<0 or angles.max()>=120):
        raise ValueError("Invalid purchases")
    np.testing.assert_array_equal(y.reshape(-1,2).sum(1),np.ones(n*2))
    models = frozen()
    scores = []
    for b in BUDGETS:
        m = models[str(b)]
        data = x[...,[0,1,b+1] if b else [0,1]]
        scores.append(m["weights"][0]+np.arcsinh(data/m["scale"])@m["weights"][1:])
    return np.stack(scores,axis=-1),y


def temperature(z,y):
    def loss(t):
        return np.mean(np.logaddexp(0,z/t)-y*(z/t))
    result = minimize_scalar(loss,method="bounded",bounds=(.1,10.))
    if not result.success:
        raise ValueError("Temperature fit failed")
    return result.x


def calibrate():
    z,y = logits("calibration")
    temps = [[temperature(z[:,:,i,j],y) for j in range(len(BUDGETS))] for i in range(len(ARMS))]
    record = dict(models=HASH,arms=ARMS,budgets=BUDGETS,levels=LEVELS,temperatures=temps,
                  calibration=sha256((OUT/"calibration.npz").read_bytes()).hexdigest())
    with LOCK.open("x") as f:
        json.dump(record,f,indent=2)
    print(sha256(LOCK.read_bytes()).hexdigest())


def online_halt(models,temperatures,image,level=.95):
    """Callback for adaptive.replay using the selected arm's temperature vector."""
    def halt(prior,history):
        b = len(history)
        if b>=BUDGETS[-1]:
            return True
        if b not in BUDGETS:
            return False
        m = models[str(b)]
        x = np.array([image,prior]+([history[-1][1]] if b else []))
        score = m["weights"][0]+np.arcsinh(x/m["scale"])@m["weights"][1:]
        p = expit(score/temperatures[BUDGETS.index(b)])
        return max(p,1-p)>=level
    return halt


def first_crossing(p,level):
    done = np.maximum(p,1-p)>=level
    done[...,-1] = True
    idx = done.argmax(-1)
    return np.take_along_axis(p,idx[...,None],axis=-1)[...,0],15+np.array(BUDGETS)[idx]


def reliability(p,y):
    bins = np.minimum((10*p).astype(int),9)
    return sum(abs((p[bins==i]-y[bins==i]).sum()) for i in range(10))/y.size


def measure(p,y,views,full,samples=None):
    miss = (p<.5)&y
    alarm = (p>=.5)&~y
    early = views<25
    changed = (p>=.5)!=(full>=.5)
    row = dict(cases=y.size,views=views.mean(),early=early.sum(),miss=miss.sum(),
               alarm=alarm.sum(),changed=changed.sum(),new_miss=(changed&miss).sum(),
               fixed_miss=(changed&y&~miss).sum(),early_errors=((miss|alarm)&early).sum(),
               early_misses=(miss&early).sum(),
               brier=np.mean((p-y)**2),ece=reliability(p,y),
               logloss=-np.log(np.clip(np.where(y,p,1-p),1e-15,1)).mean())
    if samples is not None:
        for name,value in (("miss",miss.astype(int)-((full<.5)&y)),
                           ("error",(miss|alarm).astype(int)-((full>=.5)!=y)),
                           ("saved",(25-views)/y.size)):
            sums = value.sum(1)
            row[name+"_delta"] = sums.sum()
            row[name+"_lo"],row[name+"_hi"] = np.percentile(sums[samples].sum(1),[2.5,97.5])
    return row


def save(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def evaluate(expected):
    raw = LOCK.read_bytes()
    if sha256(raw).hexdigest()!=expected:
        raise ValueError("Calibration lock changed")
    record = json.loads(raw)
    if record["models"]!=HASH or record["levels"]!=list(LEVELS):
        raise ValueError("Wrong protocol")
    if record["arms"]!=list(ARMS) or record["budgets"]!=list(BUDGETS):
        raise ValueError("Arm or checkpoint order changed")
    models = frozen()
    summary,checkpoints = [],[]
    for group in ("nominal","shift"):
        z,y = logits(group)
        with np.load(OUT/f"{group}.npz") as f:
            paths = f["paths"]
        samples = np.random.default_rng(41903).integers(len(y),size=(5000,len(y)))
        for mode,t in (("raw",1.),("scaled",record["temperatures"])):
            prob = expit(z/t)
            for i,arm in enumerate(ARMS):
                p = prob[:,:,i]
                full = p[...,-1]
                if mode=="scaled":
                    q,v = first_crossing(p,.95)
                    for path,expected_views in zip(paths[:,:,i].reshape(-1,22),v.ravel()):
                        halt = online_halt(models,t[i],path[0])
                        h = list(zip(path[12:],path[2:12]))
                        used = next(b for b in range(11) if halt(path[1],h[:b]))
                        if used+15!=expected_views:
                            raise ValueError("Stopping replay mismatch")
                    print(group,arm,"initial vs full changes",((p[...,0]>=.5)!=(full>=.5)).sum())
                for flux,sl in (("all",slice(None)),("2000",slice(0,2)),("20000",slice(2,4))):
                    meta = dict(group=group,mode=mode,arm=arm,flux=flux)
                    truth = y[:,sl]
                    for j,b in enumerate(BUDGETS):
                        q = p[:,sl,j]
                        checkpoints.append(dict(**meta,views=15+b,brier=np.mean((q-truth)**2),
                                                ece=reliability(q,truth)))
                    for level in (1.,*LEVELS):
                        if level==1.:
                            q,v = full,np.full(y.shape,25)
                        else:
                            q,v = first_crossing(p,level)
                        summary.append(dict(**meta,level=level,
                                            **measure(q[:,sl],truth,v[:,sl],full[:,sl],
                                                      samples if flux=="all" else None)))
    save("summary.csv",summary)
    save("checkpoints.csv",checkpoints)


if __name__=="__main__":
    if sys.argv[1:]==["--calibrate"]:
        calibrate()
    elif len(sys.argv)==2:
        evaluate(sys.argv[1])
    else:
        raise SystemExit("Use --calibrate first, then supply the lock digest")
