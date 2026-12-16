"""Grouped development comparison. No reserved data or test-time fitting."""
import csv
import numpy as np
from src.cost_audit import ARMS, SEEDS, DEST, TIE, RATIOS, QUOTAS, folds, calibrate
from src.prevalence import take, RATES
from src.separability import ROBUST, auc

OUT = DEST.parent/"refinement_v1"


def fit_predict(x, y, fit):
    # Robust scaling from fit scenes only, intercept unpenalized.
    scale = np.median(abs(x[fit]), axis=0)
    z = np.arcsinh(x / np.maximum(scale, 1e-6))
    design = np.column_stack((np.ones(len(x)), z))
    p = calibrate(design[fit], y[fit].astype(float), design)
    positives = np.sort(p[fit & y])
    cutoff = positives[len(positives)//10]
    return p, cutoff


def review_mass(w, p, call, mandatory, rate, ratio, quota, tie):
    # Prior shift from balanced fitting to scenario prevalence.
    post = p*rate / (p*rate + (1-p)*(1-rate))
    loss = np.where(call, 1-post, ratio*post)
    budget = w.sum()*quota//640
    if w[mandatory].sum() > budget:
        raise ValueError("Mandatory cases exceed capacity")
    return take(w, np.where(mandatory, -np.inf, -loss), tie, budget)


def save(name, rows):
    with (OUT/name).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=False)
    logs, initial, risk = [], [], []
    with np.load(ROBUST/"42.npz") as z:
        fbp = z["validation_fbp"]
    for arm in ARMS:
        with np.load(DEST/f"{arm}_policies.npz") as z:
            meta, xs = z["meta"], z["x"]
            np.testing.assert_array_equal(z["seeds"], SEEDS)
            np.testing.assert_array_equal(meta, fbp[:,:5])
        y = meta[:,4].astype(bool)
        batches = list(folds(meta[:,0]))
        assert all(i.sum()==160 and y[i].sum()==80 for i in batches)
        saved = {}
        for k, x in enumerate(xs):
            methods = dict(fixed=x[:, :1], cnn=x[:, :1], image=x[:,2:3],
                           counts=x[:,3:4], fusion=x[:,2:4])
            if arm == "all":
                methods["fbp_fixed"] = fbp[:,5:6]
            for method, data in methods.items():
                cap = fbp[:,6] if method=="fbp_fixed" else x[:,1]
                must = cap < .5
                prob = np.empty(len(y))
                call = np.zeros(len(y),bool)
                areas = []
                for fold, held in enumerate(batches):
                    fit = ~held & ~must
                    p, t = fit_predict(data,y,fit)
                    if method in ("fixed","fbp_fixed"):
                        t = .5
                        decision = data[:,0] >= t
                    else:
                        decision = p >= t
                    prob[held] = p[held]
                    call[held] = decision[held]
                    idx = held & ~must
                    score = data[:,0] if method in ("fixed","fbp_fixed") else p
                    areas.append(auc(y[idx],score[idx]))
                    logs.append(dict(arm=arm,seed=SEEDS[k],method=method,fold=fold,cutoff=t,
                                     fit_misses=int((fit & y & ~decision).sum()),auc=areas[-1]))
                saved[f"{method}_{k}"] = np.stack((prob,call,must))
                m = y & ~call
                a = ~y & call
                initial.append(dict(arm=arm,seed=SEEDS[k],method=method,auc=np.mean(areas),
                                    misses=int((m & ~must).sum()),alarms=int((a & ~must).sum()),
                                    mandatory=int(must.sum())))
                for r in RATES:
                    w = np.where(y,r,1000-r)
                    for q in QUOTAS:
                        for ratio in RATIOS:
                            d = np.empty_like(w)
                            for i in batches:
                                d[i] = review_mass(w[i],prob[i],call[i],must[i],r/1000,ratio,q,TIE[i])
                            assert (d[must]==w[must]).all() and d.sum()==q*500
                            misses, alarms = (w-d)[m].sum()/32, (w-d)[a].sum()/32
                            risk.append(dict(arm=arm,seed=SEEDS[k],method=method,rate=r/1000,
                                             quota=q,ratio=ratio,misses=misses,alarms=alarms,
                                             loss=ratio*misses+alarms))
        np.savez_compressed(OUT/f"{arm}.npz",meta=meta,seeds=SEEDS,**saved)
    save("folds.csv",logs)
    save("initial.csv",initial)
    save("risk.csv",risk)
    for rows, keys, metrics, name in [
            (initial,("arm","method"),("auc","misses","alarms","mandatory"),"summary"),
            (risk,("arm","method","rate","quota","ratio"),("misses","alarms","loss"),"scenarios")]:
        groups = {}
        for row in rows:
            groups.setdefault(tuple(row[k] for k in keys),[]).append([row[k] for k in metrics])
        save(name+".csv",[dict(**dict(zip(keys,key)),**dict(zip(metrics,np.mean(values,0))))
                          for key,values in groups.items()])


if __name__ == "__main__":
    main()
