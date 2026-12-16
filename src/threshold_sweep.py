"""Intensity sensitivity on frozen V2 development predictions only."""
import csv
import json
import numpy as np
from scipy.ndimage import gaussian_filter
from src.detectability import OUT, METHODS, ROOT, VIEWS, FLUX, connected

CUTS = np.arange(35, 66, 5) / 100
MID = 3
DEST = OUT.parent/"threshold_v1"


def classify(image, seeds, adj):
    if not np.isfinite(image).all():
        raise ValueError("Nonfinite image")
    answers = []
    for t in CUTS:
        try:
            answers.append(int(connected(image >= t, seeds, adj == 8)))
        except ValueError:
            answers.append(-1)
    return answers


def choose(pred, truth):
    # Equal class sizes. Wrong or unresolved counts once. Tie nearest 0.5, then lower.
    errors = (pred != truth[:,None]).sum(axis=0)
    return min(range(len(CUTS)), key=lambda i: (errors[i],abs(i-MID),i))


def counts(p, y):
    return dict(miss=int(((p==0)&(y==1)).sum()), alarm=int(((p==1)&(y==0)).sum()),
                review=int((p==-1).sum()), wrong_or_review=int((p!=y).sum()))


def collect(split):
    if split not in ("train","validation"):
        raise ValueError(split)
    records, calls = [], []
    for path in sorted((ROOT/split).glob("*.npz")):
        preds = np.load(OUT/split/(path.stem+".npy"))
        with np.load(path) as z:
            seeds=z["centers_yx"]
            for h,(v,f) in enumerate((v,f) for v in VIEWS for f in FLUX):
                scans=z[f"fbp_{v}_{f}"]
                for slot,t in enumerate(z["bridge"]):
                    images=[scans[slot],gaussian_filter(scans[slot],1),*preds[:,h,slot]]
                    records.append([int(path.stem),v,f,slot,int(t)])
                    calls.append([[classify(im,seeds,a) for im in images] for a in (4,8)])
    meta=np.asarray(records)
    data=np.asarray(calls,dtype=np.int8)
    assert len(meta)==(3200 if split=="train" else 640)
    with (OUT/(split+"_calls.csv")).open() as f:
        old=list(csv.DictReader(f))
    assert len(old)==len(meta)*12
    for i,row in enumerate(old):
        k,a,m=i//12,(i//6)%2,i%6
        assert list(meta[k])==[int(row[x]) for x in ("key","views","flux","slot","truth")]
        assert int(row["adj"])==(4,8)[a] and row["method"]==METHODS[m]
        assert data[k,a,m,MID]==int(row["pred"])
    np.savez_compressed(DEST/(split+".npz"),meta=meta,calls=data,cuts=CUTS,methods=METHODS)
    print(split,len(meta),"matched",len(old),flush=True)
    return meta,data


def losses(p,b,y):
    return (p==0)&(b==1)&(y[:,None]==1)


def main():
    DEST.mkdir(exist_ok=False)
    train,x=collect("train")
    selected=[[choose(x[:,a,m],train[:,-1]) for m in range(6)] for a in range(2)]
    (DEST/"selected.json").write_text(json.dumps(CUTS[selected].tolist()))
    meta,valid=collect("validation")
    assert not set(train[:,0]) & set(meta[:,0])
    y=meta[:,-1]
    output=[]
    for a,adj in enumerate((4,8)):
        b=valid[:,a,0]
        for m,name in enumerate(METHODS):
            p=valid[:,a,m]
            lost=losses(p,b,y)
            invented=(p==1)&(b==0)&(y[:,None]==0)
            for j,t in enumerate(CUTS):
                output.append(dict(adj=adj,method=name,cut=t,selected=int(selected[a][m]==j),
                                   **counts(p[:,j],y),lost=lost[:,j].sum(),
                                   invented=invented[:,j].sum(),
                                   same_losses=(lost[:,j]&lost[:,MID]).sum(),
                                   same_inventions=(invented[:,j]&invented[:,MID]).sum()))
            if a==0:
                print(name,"cut",CUTS[selected[a][m]],counts(p[:,selected[a][m]],y),
                      "lost",lost.sum(0),"same",(lost&lost[:,MID,None]).sum(0))
    with (DEST/"validation.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=output[0].keys())
        w.writeheader()
        w.writerows(output)


if __name__=="__main__":
    main()
