"""Validate image-only review ranking on development data, never test data."""
import csv
import json
import numpy as np
from src.connection_scores import BASE, ROOT, MODELS, OUT, strength
from src.bridge_v2 import VIEWS, FLUX
from src.robustness import boundary, evaluate as roc_evaluate

FOLDER=BASE/"outputs/horizon_v1/42"


def decisions(d,quota):
    """A fixed score threshold, shared review budget and label-independent ties."""
    mandatory=d[:,6]<.5
    if mandatory.sum()>quota or quota>=len(d):
        raise ValueError("Infeasible review quota")
    tie=np.random.default_rng(26405).permutation(len(d))
    order=np.lexsort((tie,np.abs(d[:,5]-.5),~mandatory))
    defer=np.zeros(len(d),bool)
    defer[order[:quota]]=True
    return defer


def evaluate(d,quota):
    defer=decisions(d,quota)
    t=d[:,4]==1
    pred=d[:,5]>=.5
    miss=t&~pred
    alarm=~t&pred
    available=d[:,6]>=.5
    keep=(len(d)-quota)/available.sum()
    missed=int((miss&~defer).sum())
    alarms=int((alarm&~defer).sum())
    return dict(review=quota,mandatory=int((~available).sum()),
                deferred_bridges=int((t&defer).sum()),miss=missed,alarm=alarms,
                correct_releases=int((~t&~pred&~defer).sum()),
                risk=(missed+alarms)/(len(d)-quota),
                random_miss=float((miss&available).sum()*keep),
                random_alarm=float((alarm&available).sum()*keep),
                random_risk=float(((miss|alarm)&available).sum()/available.sum()))


def interval(d,quota=64):
    # Recompute the quota for every resampled cohort of complete scenes.
    assert len(d)==640 and (d[:,0].reshape(40,16)==d[::16,0,None]).all()
    rng=np.random.default_rng(26406)
    results=[]
    for _ in range(50):
        idx=(16*rng.integers(40,size=(100,40,1))+np.arange(16)).reshape(100,-1)
        score=d[idx,5]
        mandatory=d[idx,6]<.5
        assert np.all(mandatory.sum(1)<=quota)
        priority=np.where(mandatory,-1.,np.abs(score-.5))
        tie=np.random.default_rng(26405).permutation(640)
        selected=np.lexsort((tie[idx],priority),axis=1)[:,:quota]
        auto=np.ones_like(mandatory)
        np.put_along_axis(auto,selected,False,axis=1)
        error=(score>=.5)!=(d[idx,4]==1)
        random=(error&~mandatory).sum(1)/(~mandatory).sum(1)
        results.extend(100*((auto&error).sum(1)/(640-quota)-random))
    return np.percentile(results,[2.5,97.5])


def save(name,rows):
    with (FOLDER/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def read_horizon(ref):
    run=json.loads((FOLDER/"run.json").read_text())
    assert "end" in run and run["epochs"]==20 and run["patience"]==4
    keys=run["validation"]
    np.testing.assert_array_equal(keys,ref[::16,0])
    with (FOLDER/"history.csv").open() as f:
        hist=list(csv.DictReader(f))
    data={}; results=[]
    for name in MODELS:
        vals=np.asarray([float(r["validation_l1"]) for r in hist if r["model"]==name])
        assert 12<=len(vals)<=20
        for suffix,cap in [("_early",8),("",len(vals))]:
            model=name+suffix
            images=np.load(FOLDER/f"validation_{model}.npy",mmap_mode="r")
            assert images.shape==(40,4,2,2,128,128)
            rows=[]; mae=[]
            for i,key in enumerate(keys):
                with np.load(ROOT/"validation"/f"{key:04}.npz") as z:
                    seeds,truth=z["centers_yx"],z["bridge"]
                    mae.append(abs(images[i]-z["clean"]).mean())
                for j,v in enumerate(VIEWS):
                    for k,f in enumerate(FLUX):
                        for slot,t in enumerate(truth):
                            rows.append([key,v,f,slot,t,*strength(images[i,j,k,slot],seeds)])
            d=np.asarray(rows)
            np.testing.assert_array_equal(d[:,:5],ref[:,:5])
            assert abs(np.mean(mae)-vals[:cap].min())<1e-6
            data[model]=d
            cutoff,fraction=boundary(d[d[:,4]==0,5],.25)
            matched=roc_evaluate(d,cutoff,fraction)["forced_misses"]
            results.append(dict(matched25=matched,model=model,epochs=cap,best_epoch=1+vals[:cap].argmin(),
                                l1=vals[:cap].min(),**evaluate(d,int((d[:,6]<.5).sum()))))
    save("horizon.csv",results)
    np.savez_compressed(FOLDER/"connection_scores.npz",**data)
    return data


def main():
    with np.load(OUT/"42.npz") as z:
        methods={m:z["validation_"+m] for m in ("fbp","gaussian")}
    methods.update(read_horizon(methods["fbp"]))
    results=[]
    for m,d in methods.items():
        for quota in (32,64,128):
            r=evaluate(d,quota)
            lo,hi=interval(d) if quota==64 else ("","")
            results.append(dict(method=m,**r,delta_pp=100*(r["risk"]-r["random_risk"]),lo=lo,hi=hi))
    save("review.csv",results)
    rows=[]
    for seed in range(42,47):
        with np.load(OUT/f"{seed}.npz") as z:
            for m in MODELS:
                d=z["validation_"+m]
                np.testing.assert_array_equal(d[:,:5],methods["fbp"][:,:5])
                rows.append(dict(seed=seed,method=m,**evaluate(d,64)))
    save("previous_seeds.csv",rows)
    print("Checked all paired horizons and 20 previous runs")


if __name__=="__main__":
    main()
