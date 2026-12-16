"""Development-only paired comparisons for single and mixture templates."""
import csv
import numpy as np
from src.shape_mix import BANK, OUT, N
from src.freeze import fit,predict
from src.one_view_score import stats


def save(name,rows):
    with (OUT/name).open("x",newline="") as f:
        wr = csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)


def main():
    with (OUT/"features.csv").open() as f:
        rows = list(csv.DictReader(f))
    names = list(dict.fromkeys(a["policy"] for a in rows))
    assert len(names)==7 and len(rows)==N*4*len(names)
    by = {name:[a for a in rows if a["policy"]==name] for name in names}
    def col(name,key):
        return np.array([float(a[key]) for a in by[name]])
    k = np.arange(N*4)
    for name in names:
        np.testing.assert_array_equal(col(name,"scene"),k//4)
        np.testing.assert_array_equal(col(name,"flux"),np.where(k%4<2,2000,20000))
        np.testing.assert_array_equal(col(name,"slot"),k%2)
        for feature in ("initial","single","mix"):
            np.testing.assert_array_equal(col(name,feature),col("random",feature))
    y = []
    for n in range(N):
        with np.load(BANK/f"{n}.npz") as z:
            y.extend(z["labels"].tolist()*2)
    y = np.array(y,bool)
    train = k<320
    preds = {}
    for base,key in [("single","one"),("mix","many")]:
        x = np.column_stack([col("random",f) for f in ("initial",base)])
        baseline = fit(x,y,train)
        preds[base+"_reuse"] = predict(x,baseline)[~train]
        # Keep the same five policy sources as pilot 1, excluding new selectors.
        pool = [np.column_stack((x,col(name,key))) for name in names if name not in ("mean","worst")]
        model = fit(np.vstack(pool),np.tile(y,len(pool)),np.tile(train,len(pool)))
        for name in names:
            delta = col(name,key)
            preds[base+"_ml_"+name] = predict(np.column_stack((x,delta)),model)[~train]
            # Recompute the evidence feature without fitting an extra coefficient.
            updated = x.copy()
            updated[:,1] += delta
            preds[base+"_direct_"+name] = predict(updated,baseline)[~train]
    y = y[~train]
    with np.load(BANK/"evaluation.npz") as z:
        np.testing.assert_array_equal(z["truth"],y)
        for name in ("reuse","random","midpoint","orientation","physics","repeat"):
            label = "single_reuse" if name=="reuse" else "single_ml_"+name
            print("Pilot 1 call differences",name,int(((z[name]>=.5)!=(preds[label]>=.5)).sum()))
    summary,comp,errors = [],[],{}
    for name,p in preds.items():
        v,err = stats(p,y)
        errors[name] = err.reshape(80,4).sum(1)
        summary.append(dict(method=name,misses=int(v[0]),alarms=int(v[1]),errors=int(err.sum()),
                            auc=v[2],brier=v[3]))
    draws = np.random.default_rng(31703).integers(80,size=(5000,80))
    for name in preds:
        base = name.split("_")[0]
        refs = [base+"_reuse","single_reuse"]
        if name.startswith("mix_"):
            refs.append(name.replace("mix_","single_"))
        if not name.endswith("reuse"):
            refs.append(name.rsplit("_",1)[0]+"_random")
        for ref in dict.fromkeys(refs):
            if name==ref:
                continue
            diff = errors[name]-errors[ref]
            lo,hi = np.percentile(diff[draws].sum(1),[2.5,97.5])
            comp.append(dict(method=name,vs=ref,delta=diff.sum(),low=lo,high=hi))
    save("summary.csv",summary)
    save("paired.csv",comp)
    np.savez_compressed(OUT/"calls.npz",truth=y,**preds)
    for name in names:
        print(name,"same angle as physics",int((col(name,"index")[~train]==col("physics","index")[~train]).sum()))


if __name__=="__main__":
    main()
