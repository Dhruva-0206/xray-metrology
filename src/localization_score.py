"""Replay pilot 2 fits, compare matched perturbations conditional on those fits."""
import csv
import numpy as np
from src.independent_eval import select
from src.localization_study import OUT, PREV, START, STOP
from src.freeze import fit, predict
from src.one_view_score import stats


def save(name,rows):
    with (OUT/name).open("x",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def refit():
    from src.shape_mix import BANK
    with (PREV/"features.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if int(r["scene"])<START]
    y = []
    for n in range(START):
        with np.load(BANK/f"{n}.npz") as z:
            y.extend(z["labels"].tolist()*2)
    y = np.asarray(y,bool)
    pool = []
    for name in ("random","midpoint","orientation","physics","repeat"):
        rr = [r for r in rows if r["policy"]==name]
        assert [int(r["scene"]) for r in rr]==list(np.arange(START).repeat(4))
        pool.append(np.array([[float(r[k]) for k in ("initial","mix","many")] for r in rr]))
    return (fit(pool[0][:,:2],y,np.ones(len(y),bool)),
            fit(np.vstack(pool),np.tile(y,5),np.ones(len(y)*5,bool)))


def scores(p,y,tie):
    call = p>=.5
    mask = select(p,call,np.zeros_like(y),tie,32)
    miss = y & ~call & ~mask
    alarm = ~y & call & ~mask
    metrics,errors = stats(p,y)
    v = dict(misses=int(metrics[0]),alarms=int(metrics[1]),errors=int(errors.sum()),
             auc=metrics[2],brier=metrics[3],auto_misses=int(miss.sum()),
             auto_alarms=int(alarm.sum()),loss=int(5*miss.sum()+alarm.sum()))
    return v,np.stack((errors,miss,alarm,5*miss+alarm),axis=-1).reshape(-1,4,4).sum(1)


def main():
    reuse,model = refit()
    with (OUT/"features.csv").open() as f:
        rows = list(csv.DictReader(f))
    with np.load(PREV/"calls.npz") as z:
        y,base,added = z["truth"],z["mix_reuse"],z["mix_ml_mean"]
    assert len(y)==(STOP-START)*4
    tie = np.random.default_rng(31704).permutation(len(y))
    draw = np.random.default_rng(31705).integers(80,size=(5000,80))
    results,intervals,cache,ref = [],[],{},{}
    for name in dict.fromkeys(r["variant"] for r in rows):
        rr = [r for r in rows if r["variant"]==name]
        def col(k):
            return np.array([float(r[k]) for r in rr])
        i = np.arange(len(y))
        np.testing.assert_array_equal(col("scene"),START+i//4)
        np.testing.assert_array_equal(col("slot"),i%2)
        np.testing.assert_array_equal(col("flux"),np.where(i%4<2,2000,20000))
        x = np.column_stack((col("initial"),col("mix")))
        if name=="reference":
            for k in ("center_error","gap_error","outer_rmse"):
                print(k,np.percentile(col(k),[50,90]))
            print("Weak fits",col("weak").sum())
            refidx = col("index")
        delta = abs(col("index")-refidx)
        change = np.minimum(delta,120-delta)*1.5
        for mode in ("reuse","fixed","selected"):
            p = predict(x,reuse) if mode=="reuse" else predict(np.column_stack((x,col(mode))),model)
            v,counts = scores(p,y,tie)
            if name=="reference":
                np.testing.assert_allclose(p,base if mode=="reuse" else added,atol=1e-9)
                ref[mode] = p,counts
            old,orig = ref[mode]
            cache[name+"_"+mode] = p
            results.append(dict(variant=name,mode=mode,**v,flips=int(((p>=.5)!=(old>=.5)).sum()),
                                angle_changes=int((delta!=0).sum()),mean_angle_deg=change.mean(),
                                p90_angle_deg=np.percentile(change,90)))
            diff = counts-orig
            lo,hi = np.percentile(diff[draw].sum(1),[2.5,97.5],axis=0)
            for j,metric in enumerate(("errors","auto_misses","auto_alarms","loss")):
                intervals.append(dict(variant=name,mode=mode,metric=metric,
                                      delta=diff[:,j].sum(),low=lo[j],high=hi[j]))
    save("summary.csv",results)
    save("paired.csv",intervals)
    np.savez_compressed(OUT/"predictions.npz",truth=y,**cache)


if __name__=="__main__":
    main()
