"""Apply the frozen threshold rule once to independent calibration data."""
import csv
import json
import numpy as np
from src.freeze import LOCK, OUT, digest, predict, COLS, ARMS, SEEDS
from src.bridge_v2 import ROOT, BASE, layout
from src.matched_review import preference, TIE
from src.separability import auc

THRESHOLDS = BASE/"docs/calibrated_v1.json"


def cutoff(p,y,mandatory):
    positives = np.sort(p[y & ~mandatory])
    if not len(positives) or not np.isfinite(p).all():
        raise ValueError("Invalid calibration sample")
    return float(positives[len(positives)//10])


def outcomes(y, call, d):
    return dict(misses=int((y & ~call & ~d).sum()), alarms=int((~y & call & ~d).sum()),
                correct_releases=int((~y & ~call & ~d).sum()))


def main():
    lock = json.loads(LOCK.read_text())
    assert LOCK.read_bytes()==(OUT/"lock.json").read_bytes()
    assert lock["columns"]==COLS and lock["miss_percent"]==10
    keys = lock["calibration_keys"]
    assert keys==sorted(k for s,_,k in layout() if s=="calibration")
    if THRESHOLDS.exists():
        raise FileExistsError(THRESHOLDS)
    features = {}
    for arm in ARMS:
        for seed in SEEDS:
            prefix = f"{seed}_{arm}"
            cost = np.load(OUT/f"{prefix}_costs.npy").reshape(640,2,12)
            ev = preference(cost)
            scores = np.load(OUT/f"{prefix}_strength.npy")
            x = np.column_stack((scores[:,:2],ev[:,1],ev[:,0]))
            assert x.shape==(640,4) and np.isfinite(x).all()
            features[prefix] = x
    truth = []
    for key in keys:
        with np.load(ROOT/"calibration"/f"{key:04}.npz") as z:
            assert sorted(z["bridge"].tolist())==[0,1]
            truth.extend(z["bridge"].tolist()*8)
    y = np.array(truth,bool)
    fbp = np.load(OUT/"fbp.npy").reshape(640,2)
    result = dict(freeze_sha256=digest(LOCK),thresholds={})
    rows, cache = [], dict(truth=y,keys=keys)
    for arm in ARMS:
        for seed in SEEDS:
            prefix = f"{seed}_{arm}"
            x = features[prefix]
            cache[prefix] = x
            models = dict(lock["models"][arm][str(seed)])
            if arm=="all":
                models["fbp_fixed"] = lock["fbp_fixed"]
            result["thresholds"][prefix] = {}
            for name, model in models.items():
                data = fbp if name=="fbp_fixed" else x
                must = data[:,1]<.5
                p = predict(data[:,COLS.get(name,[0])],model)
                fixed = name in ("fixed","fbp_fixed")
                threshold = .5 if fixed else cutoff(p,y,must)
                score = data[:,0] if fixed else p
                call = score>=threshold
                result["thresholds"][prefix][name] = threshold
                if not fixed:
                    assert (y & ~must & ~call).sum() <= (y & ~must).sum()//10
                row = dict(arm=arm,seed=seed,method=name,threshold=threshold,
                           mandatory=int(must.sum()),auc=auc(y[~must],score[~must]),
                           **outcomes(y,call,must))
                if must.sum() <= 64:
                    loss = np.where(call,1-p,5*p)
                    order = np.lexsort((TIE,-loss,~must))
                    d = np.zeros(640,bool)
                    d[order[:64]] = True
                    assert d.sum()==64 and d[must].all()
                    row.update({"auto_"+k:v for k,v in outcomes(y,call,d).items()})
                    cache[prefix+"_"+name] = np.stack((p,call,d))
                else:
                    row.update(auto_misses=None,auto_alarms=None,auto_correct_releases=None)
                rows.append(row)
    with (OUT/"metrics.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(OUT/"predictions.npz",**cache)
    with THRESHOLDS.open("x") as f:
        json.dump(result,f,indent=2,sort_keys=True)
        f.write("\n")
    print("Threshold lock",digest(THRESHOLDS),len(rows))


if __name__=="__main__":
    main()
