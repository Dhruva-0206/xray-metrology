"""Common budget-specific readout, paired scene evaluation and causal stopping."""
import csv
import json

import numpy as np

from src.adaptive import BUDGETS, POLICIES, OUT, FIRST, N, VISIBLE
from src.freeze import fit, predict
from src.separability import auc

CUT = 160
ARMS = {"adaptive":[0],"uniform":[1],"static":[2],"random":list(range(3,len(POLICIES)))}


def online_stop(models,image):
    """Pass this callback to replay to stop before requesting another view."""
    def halt(prior,history):
        b = len(history)
        if b not in BUDGETS:
            return False
        if b==BUDGETS[-1]:
            return True
        x = [image,prior]+([history[-1][1]] if b else [])
        prob = predict(np.array([x]),models[str(b)])[0]
        return prob<=.05 or prob>=.95
    return halt


def stop(p):
    # Columns correspond to checkpoints, including the initial 15-view scan.
    confident = (p<=.05)|(p>=.95)
    confident[...,-1] = True
    first = confident.argmax(-1)
    return np.take_along_axis(p,first[...,None],axis=-1)[...,0],np.array(BUDGETS)[first]


def write(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def read():
    entries = json.loads((OUT/"manifest.json").read_text())
    truth = np.array([e["labels"]*2 for e in entries],bool).reshape(-1)
    with (OUT/"paths.csv").open() as f:
        rows = list(csv.DictReader(f))
    for i,r in enumerate(rows):
        case,p = divmod(i,len(POLICIES))
        if (int(r["key"]),int(r["case"]),r["policy"])!=(FIRST+case//4,case%4,POLICIES[p]):
            raise ValueError("Unpaired path")
    def matrix(k):
        return np.array([float(r[k]) for r in rows]).reshape(N*4,-1)
    angles = np.stack([matrix(f"angle{i}") for i in range(1,11)],axis=-1)
    if np.isin(angles,VISIBLE).any() or (np.diff(np.sort(angles),axis=-1)==0).any():
        raise ValueError("Repeat exposure")
    models,probs = {},[]
    for b in BUDGETS:
        cols = ["image","prior"]+([f"delta{b}"] if b else [])
        x = np.stack([matrix(k) for k in cols],axis=-1)
        # Exactly one trajectory per strategy in training. No evaluation rows.
        train = x[:CUT*4,:4].reshape(-1,len(cols))
        y = np.repeat(truth[:CUT*4],4)
        model = fit(train,y,np.ones(len(y),bool))
        models[str(b)] = model
        test = x[CUT*4:]
        probs.append(predict(test.reshape(-1,len(cols)),model).reshape(test.shape[:2]))
    (OUT/"models.json").write_text(json.dumps(models,indent=2))
    return truth[CUT*4:],np.stack(probs,axis=-1),angles[CUT*4:]


def main():
    y,p,angles = read()
    early,extra = stop(p)
    np.savez(OUT/"evaluation.npz",truth=y,probabilities=p,early=early,extra=extra)
    print("Adaptive vs static paths differing",np.any(angles[:,0]!=angles[:,2],axis=1).sum())
    samples = np.random.default_rng(41803).integers(N-CUT,size=(5000,N-CUT))
    summary,comparisons = [],[]
    for b in (*BUDGETS,"stop"):
        prob = early if b=="stop" else p[:,:,BUDGETS.index(b)]
        costs = {}
        for name,ix in ARMS.items():
            q = prob[:,ix]
            miss = (q<.5)&y[:,None]
            alarm = (q>=.5)&~y[:,None]
            brier = (q-y[:,None])**2
            errors = (miss|alarm).astype(float)
            costs[name] = np.column_stack([v.mean(1).reshape(-1,4).sum(1)
                                           for v in (errors,5*miss.astype(float)+alarm,brier/len(y))])
            summary.append(dict(extra=b,arm=name,mean_extra=extra[:,ix].mean() if b=="stop" else b,
                                misses=miss.sum(0).mean(),alarms=alarm.sum(0).mean(),
                                errors=costs[name][:,0].sum(),weighted=costs[name][:,1].sum(),
                                auc=np.mean([auc(y,v) for v in q.T]),brier=brier.mean()))
        if b=="stop":
            continue
        if b==0:
            initial = costs["adaptive"]
            continue
        costs["initial"] = initial
        for name,values in costs.items():
            if name=="adaptive":
                continue
            delta = costs["adaptive"]-values
            ci = np.percentile(delta[samples].sum(1),[2.5,97.5],axis=0)
            for j,metric in enumerate(("errors","weighted","brier")):
                comparisons.append(dict(extra=b,baseline=name,metric=metric,
                                        delta=delta[:,j].sum(),lo=ci[0,j],hi=ci[1,j]))
    write("summary.csv",summary)
    write("paired.csv",comparisons)


if __name__=="__main__":
    main()
