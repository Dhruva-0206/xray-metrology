import csv
import numpy as np
from src.prepare_fits import DEST,OUT
from src.fit_surfaces import support
from src.score_review import policy, bootstrap, outcomes
from src.bridge_v2 import ROOT


def score(arm):
    c=np.load(DEST/f"{arm}_costs.npy")
    p=np.load(DEST/f"{arm}_params.npy")
    z=np.load(OUT/f"{arm}_decisions.npz")
    x=z["features"].copy()
    x[:,3]=support(c[:,0])
    # Image-only control: difference of least squared pixel changes.
    im=c[:,1].reshape(-1,3,4)
    x[:,4]=im[:,:,0].min(1)-im[:,:,1:].min((1,2))
    tie=np.random.default_rng(26405).permutation(640)
    predicted={}
    for quota in (32,64,128):
        margin,_,image,projection=policy(x,quota,tie)
        assert np.array_equal(margin,z[f"defer_{quota}"][0])
        predicted[str(quota)]=np.stack([margin,z[f"defer_{quota}"][3],image,projection])
    np.savez_compressed(DEST/f"{arm}_calls.npz",features=x,**predicted)
    # Only evaluation below uses target annotations.
    y=z["metadata"][:,4].astype(int)
    ci=bootstrap(x,y,tie)
    gap_truth=[]
    for key in z["metadata"][::16,0]:
        with np.load(ROOT/"validation"/f"{int(key):04}.npz") as g:
            gap_truth.extend([float(g["gap_px"])]*16)
    equal=np.all(c[:,0,::4]==c[:,0,1::4],axis=1)
    print(arm,"open gap MAE",np.abs(p[:,5]-gap_truth)[y==0].mean(),
          "all thin vs open cost ties",equal.sum(),
          "all edits worse",(c[:,0].min(1)>0).sum())
    for quota,d in predicted.items():
        miss,alarm=outcomes(x,y,d)
        for i,name in enumerate(("margin","prior","fitted_image","fitted_counts")):
            interval=ci[:,3,:].T.flatten() if i==3 and quota=="64" else [""]*4
            yield [arm,quota,name,miss[i],alarm[i],
                   int((~d[i]&(y==0)&(x[:,0]<.5)).sum()),
                   int((d[i]&~d[0]).sum()),*interval]


def main():
    with (DEST/"results.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("arm quota method miss alarm correct_releases changed_vs_margin miss_lo miss_hi alarm_lo alarm_hi".split())
        for arm in ("all","withheld"):
            w.writerows(score(arm))


if __name__=="__main__":
    main()
