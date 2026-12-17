"""Train checkpoint detectors and run a sequential single-pair inspection."""
import json
from hashlib import sha256

import numpy as np
from scipy.special import expit, logit
from sklearn.ensemble import GradientBoostingClassifier

from src.integrated_bank import ARMS, BUDGETS, OUT, SETS, VISIBLE, acquire, setup
from src.sensitivity_score import LOCK as OLD, cutoff, load as previous
from src.stopping_bank import THETA, SCALE, backproject
from src.stopping_score import temperature

LOCK = OUT/"policy.json"
LEVELS = (.90,.95,.99)
OLD_HASH = "91cc8386144d7bc7c05d11e6c9fa4ee6b36c13b2b5283ba2f4617b14764a3e07"


def load(group):
    first,n = SETS[group]
    with np.load(OUT/f"{group}.npz") as z:
        np.testing.assert_array_equal(z["keys"],np.arange(first,first+n))
        x,y,a = z["X"],z["y"].astype(bool),z["angles"]
    arms = 1 if group in ("fit","calibration") else len(ARMS)
    if x.shape!=(n,4,arms,6,26) or not np.isfinite(x).all():
        raise ValueError("Invalid features")
    if (a.shape!=(n,4,arms,25) or not (a[...,:15]==VISIBLE).all() or
            np.any(np.diff(np.sort(a),axis=-1)==0) or a.min()<0 or a.max()>=120):
        raise ValueError("Invalid angles")
    np.testing.assert_array_equal(y.reshape(-1,2).sum(1),np.ones(n*2))
    if arms==1:
        old,labels = previous(group)
        np.testing.assert_array_equal(y.ravel(),labels)
        new = x[:,:,0,-1].reshape(-1,26)
        np.testing.assert_allclose(new,old,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(new.astype("f"),old.astype("f"))
    return x,y,a


def train():
    if sha256(OLD.read_bytes()).hexdigest()!=OLD_HASH:
        raise ValueError("Previous detector lock mismatch")
    x,y,_ = load("fit")
    c,cy,_ = load("calibration")
    t,ty,_ = load("temperature")
    models,thresholds,temps = [],[],[]
    digest = sha256()
    for j,b in enumerate(BUDGETS):
        model = GradientBoostingClassifier(n_estimators=120,max_depth=2,min_samples_leaf=24,
                                           learning_rate=.05,random_state=41904)
        model.fit(x[:,:,0,j].reshape(-1,26),y.ravel())
        probs = model.predict_proba(c[:,:,0,j].reshape(-1,26))[:,1]
        scores = model.decision_function(t[:,:,0,j].reshape(-1,26))
        digest.update(probs.tobytes())
        digest.update(scores.tobytes())
        thresholds.append(cutoff(probs[~cy.ravel()]))
        temps.append(temperature(scores,ty.ravel()))
        models.append(model)
    if thresholds[-1]!=json.loads(OLD.read_text())["thresholds"]["full"]:
        raise ValueError("25-view threshold changed")
    return models,dict(thresholds=thresholds,temperatures=temps,levels=list(LEVELS),
                       primary=.95,budgets=list(BUDGETS),digest=digest.hexdigest())


def locked(expected):
    if sha256(LOCK.read_bytes()).hexdigest()!=expected:
        raise ValueError("Wrong integration lock")
    models,record = train()
    if json.loads(LOCK.read_text())!=record:
        raise ValueError("Fit or calibration changed")
    return models,record


def decide(score,j,record,level):
    call = score>=logit(record["thresholds"][j])
    p = expit(score/record["temperatures"][j])
    # Require confidence in the actual thresholded call, not just either class.
    halt = (np.where(call,p,1-p)>=level) | (j==len(BUDGETS)-1)
    return call,p,halt


def inspect(read,flux,blur,net,models,record,arm="adaptive",level=.95,order=None,max_views=25):
    """Consume one 128-bin vector per requested view, caching the initial scan."""
    import torch
    if max_views-15 not in BUDGETS:
        raise ValueError("Invalid view cap")
    if arm not in ARMS or level not in LEVELS or (arm=="random0" and order is None):
        raise ValueError("Unknown arm, level or missing random order")
    cache = {int(j):np.asarray(read(int(j))).copy() for j in VISIBLE}
    counts = np.column_stack(list(cache.values()))
    fbp = backproject((-np.log(np.maximum(counts,1)/flux)/SCALE).astype("f"),THETA[VISIBLE])
    with torch.inference_mode():
        image = net(torch.from_numpy(fbp.astype("f")[None,None])).numpy()[0,0]
    history = []

    def halt(b,row):
        j = BUDGETS.index(b)
        score = models[j].decision_function(row[None])[0]
        call,p,stop = decide(score,j,record,level)
        history.append((15+b,bool(call),float(p)))
        return bool(stop) or 15+b>=max_views

    _,angles = acquire(arm,*setup(image,flux,blur),flux,blur,
                       lambda j:cache[j] if j in cache else read(j),order,halt)
    return history,angles


if __name__=="__main__":
    _,record = train()
    with LOCK.open("x") as f:
        json.dump(record,f,indent=2)
    print(sha256(LOCK.read_bytes()).hexdigest())
