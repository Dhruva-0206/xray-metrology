"""PCB9 compact-array rescue and spatially blocked review validation."""
import csv
import json
import zipfile
from itertools import product

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.correction import (BASE, REGIONS, STRIP, attach, candidates, descriptor,
                            evaluate, features, fit, gap, graph, ground, layer,
                            predictions, proposals)

OUT = BASE/"outputs/recovery_v1"


def compact(im,banks):
    a = im.astype(float)
    v = gaussian_filter(a,3)-gaussian_filter(a,10)
    h,w = im.shape
    peaks = [(int(x),int(y)) for y,x in np.argwhere((v==maximum_filter(v,13)) & (v>=7))
             if 16<=x<w-16 and 16<=y<h-16]
    sam = [(x,y) for bank in banks for x,y,_ in bank]
    supported = {p for p in peaks if any(np.hypot(p[0]-x,p[1]-y)<=5 for x,y in sam)}
    keep = set()
    for x,y in peaks:
        right = [(u,t) for u,t in peaks if 17<=u-x<=26 and abs(t-y)<=5]
        down = [(u,t) for u,t in peaks if 17<=t-y<=26 and abs(u-x)<=5]
        for (u,b),(c,t) in product(right,down):
            for i,j in peaks:
                if abs(i-u)<=5 and abs(j-t)<=5 and 17<=i-c<=26 and 17<=j-b<=26:
                    square = {(x,y),(u,b),(c,t),(i,j)}
                    if len(square & supported)>=2:
                        keep.update(square)
    offsets = [4096*j+i for i in range(-8,9) for j in range(-8,9) if i*i+j*j<=64]
    return [(x,y,{4096*y+x+k for k in offsets}) for x,y in sorted(keep)]


def merge(old,new):
    return [d for d in old if all(np.hypot(d[0]-x,d[1]-y)>6 for x,y,_ in new)]+new


def edge_rows(key,objects,banks):
    X,refined = banks
    rows = []
    for i,j in sorted(graph(objects)):
        d,r = (gap(o[i],o[j]) for o in (objects,refined))
        rows.append(dict(image=key,a=i,b=j,disk=d,refined=r,
                         lo=min(objects[i][0],objects[j][0]),hi=max(objects[i][0],objects[j][0]),
                         x=descriptor(X,refined,i,j,r-d)))
    return rows


def folds(rows):
    for left in range(0,512,128):
        train = [r for r in rows if r["hi"]<left-40 or r["lo"]>=left+168]
        test = [r for r in rows if left<=(r["hi"]+r["lo"])/2<left+128]
        if test:
            yield left,train,test


def ridge(train,y,test):
    model = make_pipeline(StandardScaler(),Ridge(alpha=10))
    model.fit([r["x"] for r in train],y)
    return model.predict([r["x"] for r in test])


def rank(train,test):
    valid = [r for r in train if "truth" in r]
    predictions(valid,test)
    inner,loss = [],[]
    for _,tr,te in folds(valid):
        if not tr:
            continue
        residual = lambda r:r["disk"]-r["truth"]
        bias = ridge(tr,[residual(r) for r in tr],te)
        inner.extend(te)
        loss.extend(abs(bias-[residual(r) for r in te]))
    for row,s in zip(test,ridge(inner,loss,test)):
        row["residual_risk"] = float(s)


def report(group,rows):
    rng = np.random.default_rng(418)
    err = np.array([abs(r["corrected"]-r["truth"]) if "truth" in r else np.nan for r in rows])
    for frac in (0,.1,.2,.3):
        n = int(len(rows)*frac)
        for policy in ("random","risk","disagreement","residual_risk"):
            if not n and policy!="random":
                continue
            trials = 1000 if n and policy=="random" else 1
            order = None if policy=="random" else np.argsort([-r[policy] for r in rows],kind="stable")
            stats = []
            for _ in range(trials):
                e = err[(rng.permutation(len(rows)) if order is None else order)[n:]]
                e = e[np.isfinite(e)]
                stats.append((len(e),e.mean(),np.percentile(e,90)))
            m,mae,p90 = np.mean(stats,axis=0)
            yield dict(group=group,budget=frac,policy=policy,deferred=n,proposed=len(rows),
                       retained_matches=m,mae=mae,p90=p90)


def write(name,rows):
    with (OUT/(name+".csv")).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    train,labels,audit,results,logs = [],[],[],[],[]
    pools,diagnosis = {},[]
    with zipfile.ZipFile(BASE/"pcb9.zip") as z:
        coco = json.loads(z.read("annotations/coco_annotation_pcb9.json"))
        for group,box in (("tune",REGIONS["tune"]),("query",REGIONS["query"]),("strip",STRIP)):
            for image in coco["images"]:
                key = image["id"]
                im = np.asarray(layer(z,image).crop(box))
                gt,_ = ground(coco,key,box)
                if group=="tune":
                    disks,X = proposals(im,group,key,None)
                    pos = {j for _,j in evaluate(gt,disks)[0]}
                    train.extend(X)
                    labels.extend(int(j in pos) for j in range(len(X)))
                    continue
                disks,*banks = candidates(im,group,key)
                X,_ = features(im,disks,banks)
                old = [d for d,p in zip(disks,clf.predict_proba(X[:,:5])[:,1]) if p>=.5]
                new = compact(im,banks)
                if group=="strip" and key in (15,18):
                    _,matrix = evaluate(gt,disks)
                    proba = clf.predict_proba(X[:,:5])[:,1]
                    v = gaussian_filter(im.astype(float),4)-gaussian_filter(im.astype(float),10)
                    for idx,(x,y,mask) in enumerate(gt):
                        dist = [np.hypot(x-u,y-t) for u,t,_ in disks]
                        j = int(np.argmin(dist))
                        u,t = round(x),round(y)
                        diagnosis.append(dict(image=key,site=idx,radius=np.sqrt(len(mask)/np.pi),
                                              peak4=v[t-4:t+5,u-4:u+5].max(),
                                              nearest=dist[j],best_iou=matrix[idx].max(),
                                              nearest_score=proba[j] if dist[j]<=6 else None))
                for mode,objects in (("raw",disks),("base",old),("rescue",merge(old,new))):
                    rows = edge_rows(key,objects,features(im,objects,banks))
                    refs = attach(gt,objects,rows)
                    pairs,_ = evaluate(gt,objects)
                    audit.append(dict(group=group,image=key,mode=mode,labels=len(gt),
                                      objects=len(objects),tp=len(pairs),refs=refs,edges=len(rows),
                                      matched=sum("truth" in r for r in rows),compact=len(new)))
                    if mode!="raw":
                        pools.setdefault((group,mode),[]).extend(rows)
            if group=="tune":
                clf = fit(train,labels)["intensity"]
    write("diagnosis",diagnosis)
    write("audit",audit)
    for mode in ("base","rescue"):
        query = pools["query",mode]
        for left,tr,te in folds(query):
            rank(tr,te)
            for r in te:
                r["fold"] = left
        strip = pools["strip",mode]
        rank(query,strip)
        for group,rows in (("query",query),("strip",strip)):
            name = group+"_"+mode
            results.extend(report(name,rows))
            logs.extend(dict(group=name,**{k:v for k,v in r.items() if k!="x"}) for r in rows)
    write("review",results)
    write("edges",logs)


if __name__=="__main__":
    main()
