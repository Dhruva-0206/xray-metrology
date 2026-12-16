"""Development screen. First 80 scenes fit a common update, last 80 evaluate."""
import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from src.one_view import OUT, N, VISIBLE, AVAILABLE, plan, evidence
from src.freeze import fit, predict
from src.separability import auc


def replay(n):
    with np.load(OUT/f"{n}.npz") as z:
        records = []
        for k,image in enumerate(z["images"]):
            bank = z["banks"][k]
            flux = (2000,20000)[k//2]
            first,mu,choices,_ = plan(image,float(z["blur"]),flux,np.random.default_rng([31702,n,k]))
            prior = evidence(mu[:,:,VISIBLE],bank[:,VISIBLE])
            records.append((prior,first,choices))
        return records


def stats(p,y):
    call = p>=.5
    miss = (~call & y).astype(int)
    alarm = (call & ~y).astype(int)
    return np.array([miss.sum(),alarm.sum(),auc(y,p),np.mean((p-y)**2)]),miss+alarm


def main():
    with (OUT/"decisions.csv").open() as f:
        rows = list(csv.DictReader(f))
    names = list(dict.fromkeys(r["policy"] for r in rows))
    assert len(names)==6 and len(rows)==N*4*len(names)
    with ProcessPoolExecutor(4) as pool:
        initial = [r for scene in pool.map(replay,range(N)) for r in scene]
    for j,r in enumerate(rows):
        i = j//6
        assert int(r["scene"])==i//4 and int(r["slot"])==i%2
        assert int(r["flux"])==(2000,20000)[(i//2)%2] and r["policy"]==names[j%6]
        assert np.isclose(initial[i][1],float(r["initial"]))
        if r["policy"] in initial[i][2]:
            assert int(r["index"])==initial[i][2][r["policy"]] and int(r["index"]) in AVAILABLE
    x = np.array([[s,p] for p,s,_ in initial])
    y = np.array([int(r["bridge"]) for r in rows[::6]],bool)
    train = np.arange(len(y))<80*4
    extra = {name:np.array([float(r["extra"]) for r in rows[j::6]]) for j,name in enumerate(names)}
    # Fit on pooled choices only. Never include true-template selections.
    pool = [np.column_stack((x,extra[name])) for name in names if name!="oracle_angle"]
    model = fit(np.vstack(pool),np.tile(y,len(pool)),np.tile(train,len(pool)))
    pred = {"image":predict(x[:,:1],fit(x[:,:1],y,train)),
            "reuse":predict(x,fit(x,y,train))}
    for name in names:
        pred[name] = predict(np.column_stack((x,extra[name])),model)
    results,errors = [],{}
    for name,p in pred.items():
        values,err = stats(p[~train],y[~train])
        errors[name] = err.reshape(-1,4).sum(1)
        results.append(dict(policy=name,misses=int(values[0]),alarms=int(values[1]),
                            auc=values[2],brier=values[3]))
    samples = np.random.default_rng(31703).integers(80,size=(5000,80))
    for row in results:
        diff = errors[row["policy"]]-errors["reuse"]
        row["delta"] = diff.sum()
        row["lo"],row["hi"] = np.percentile(diff[samples].sum(1),[2.5,97.5])
        print(row["policy"],row["misses"],row["alarms"],round(row["auc"],3),row["delta"],row["lo"],row["hi"])
    with (OUT/"summary.csv").open("x",newline="") as f:
        wr = csv.DictWriter(f,fieldnames=results[0])
        wr.writeheader()
        wr.writerows(results)
    np.savez_compressed(OUT/"evaluation.npz",truth=y[~train],**{k:v[~train] for k,v in pred.items()})


if __name__=="__main__":
    main()
