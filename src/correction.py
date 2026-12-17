"""Spatial transfer of apparent-gap correction with a fixed review budget."""
import csv
import json
import zipfile

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.depth import fit
from src.hybrid import (BASE, REGIONS, candidates, evaluate, features, gap, graph,
                        ground, layer)

STRIP = (736,992,864,1632)
OUT = BASE/"outputs/correction_v1"


def descriptor(X,refined,i,j,delta):
    pair = X[[i,j]]
    radius = [np.sqrt(len(refined[k][2])/np.pi) for k in (i,j)]
    return [*pair.mean(0),*abs(pair[0]-pair[1]),np.mean(radius),delta,abs(delta)]


def proposals(im,group,key,clf):
    disks,*banks = candidates(im,group,key)
    X,refined = features(im,disks,banks)
    if group=="tune":
        return disks,X
    keep = np.flatnonzero(clf.predict_proba(X[:,:5])[:,1]>=.5) if len(X) else []
    selected = [disks[i] for i in keep]
    rows = []
    for a,b in sorted(graph(selected)):
        i,j = keep[a],keep[b]
        d,r = (gap(bank[i],bank[j]) for bank in (disks,refined))
        rows.append(dict(image=key,a=a,b=b,disk=d,refined=r,
                         x=descriptor(X,refined,i,j,r-d)))
    return selected,rows


def attach(gt,selected,rows):
    matches = {j:i for i,j in evaluate(gt,selected)[0]}
    refs = graph(gt)
    for row in rows:
        i,j = (matches.get(row[k],-1) for k in ("a","b"))
        if tuple(sorted((i,j))) in refs:
            row["truth"] = gap(gt[i],gt[j])
    return len(refs)


def predictions(train,rows):
    # Fit signed error and both absolute losses on matched development edges.
    X = np.array([r["x"] for r in train])
    errors = np.array([[r[k]-r["truth"] for k in ("disk","refined")] for r in train])
    y = np.column_stack((errors[:,0],abs(errors)))
    ids = np.array([r["image"] for r in train])
    test = np.array([r["x"] for r in rows])

    def predict(use):
        return make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(X[use],y[use]).predict(test)

    bias,ld,lr = predict(np.ones(len(X),bool)).T
    spread = np.std([predict(~np.isin(ids,group))[:,0]
                     for group in ((14,33),(24,),(15,18))],axis=0)
    for i,row in enumerate(rows):
        choice = "refined" if lr[i]<ld[i] else "disk"
        row.update(choice=choice,selected=row[choice],constant=row["disk"]-y[:,0].mean(),
                   corrected=row["disk"]-bias[i],spread=spread[i],
                   risk=spread[i]+max(0,min(ld[i],lr[i])),
                   disagreement=abs(row["disk"]-row["refined"]))


def defer(rows,key):
    order = sorted(range(len(rows)),key=lambda i:-rows[i][key])
    return set(order[:len(rows)//5])


def metrics(rows,refs):
    for policy in ("none","risk","disagreement"):
        skip = set() if policy=="none" else defer(rows,policy)
        kept = [r for i,r in enumerate(rows) if i not in skip]
        valid = [r for r in kept if "truth" in r]
        for name in ("disk","refined","constant","selected","corrected"):
            err = np.array([r[name]-r["truth"] for r in valid])
            yield dict(policy=policy,method=name,proposed=len(kept),matched=len(valid),
                       refs=refs,bias=err.mean() if len(err) else None,
                       mae=abs(err).mean() if len(err) else None,
                       p90=np.percentile(abs(err),90) if len(err) else None)


def save(name,rows):
    with (OUT/name).open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    train,labels,dev,rows,layers = [],[],[],[],[]
    with zipfile.ZipFile(BASE/"pcb9.zip") as z:
        coco = json.loads(z.read("annotations/coco_annotation_pcb9.json"))
        clf = None
        for group,box in (("tune",REGIONS["tune"]),("query",REGIONS["query"]),("strip",STRIP)):
            for image in coco["images"]:
                key = image["id"]
                im = np.asarray(layer(z,image).crop(box))
                selected,data = proposals(im,group,key,clf)
                if group=="strip":
                    rows.extend(data)
                    layers.append((key,selected,data))
                    continue
                gt,_ = ground(coco,key,box)
                if group=="tune":
                    positives = {j for _,j in evaluate(gt,selected)[0]}
                    labels.extend(int(j in positives) for j in range(len(data)))
                    train.extend(data)
                else:
                    attach(gt,selected,data)
                    dev.extend(r for r in data if "truth" in r)
            if group=="tune":
                clf = fit(train,labels)["intensity"]
    if len(dev)!=305:
        raise ValueError("Development baseline changed")
    predictions(dev,rows)
    skip = defer(rows,"risk")
    for i,r in enumerate(rows):
        r["deferred"] = i in skip
        del r["x"]
    refs = 0
    for key,selected,data in layers:
        gt,_ = ground(coco,key,STRIP)
        n = attach(gt,selected,data)
        refs += n
        print(key,len(gt),n,len(data),sum("truth" in r for r in data))
    save("edges.csv",rows)
    save("summary.csv",list(metrics(rows,refs)))
    print("Development",len(dev),"strip",len(rows),"deferred",len(skip))


if __name__=="__main__":
    main()
