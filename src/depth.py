"""Within-board boundary diagnostics and fixed-feature ablations on PCB9."""
import csv
import json
import zipfile

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.hybrid import (BASE, REGIONS, candidates, evaluate, features, gap,
                        graph, ground, layer, score)

OUT = BASE/"outputs/depth_v1"
BLOCKS = {"intensity":slice(0,5), "votes":slice(5,6), "full":slice(0,6)}


def surface(obj):
    p = np.fromiter(obj[2],dtype=int)
    x,y = p%4096,p//4096
    u,v = x-x.min(),y-y.min()
    mask = np.zeros((v.max()+1,u.max()+1),bool)
    mask[v,u] = True
    edge = ~binary_erosion(mask)[v,u]
    return np.column_stack((x[edge],y[edge]))


def distance(a,b):
    x,y = surface(a),surface(b)
    return (cKDTree(x).query(y)[0].mean()+cKDTree(y).query(x)[0].mean())/2


def sites(a,b,limit=5):
    """Mutual nearest sites in aligned reference coordinates."""
    if not a or not b:
        return {}
    x,y = [[o[:2] for o in items] for items in (a,b)]
    d,j = cKDTree(y).query(x)
    back = cKDTree(x).query(y)[1]
    return {i:int(k) for i,k in enumerate(j) if d[i]<=limit and back[k]==i}


def write(name,rows):
    with (OUT/(name+".csv")).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def fit(train,labels):
    models = {}
    for name,cols in BLOCKS.items():
        model = make_pipeline(StandardScaler(),LogisticRegression(class_weight="balanced",
                                                                 max_iter=1000))
        models[name] = model.fit(np.asarray(train)[:,cols],labels)
    return models


def diagnostics(key,gt,disks,refined):
    links = dict(evaluate(gt,disks)[0])
    if links!=dict(evaluate(gt,refined)[0]) or len(links)!=len(gt):
        raise ValueError("Expected paired matches for all annotated objects")
    objects,edges = [],{}
    for i,j in links.items():
        row = dict(image=key,site=i,changed=int(disks[j][2]!=refined[j][2]))
        for name,obj in (("truth",gt[i]),("disk",disks[j]),("refined",refined[j])):
            row[name+"_radius"] = np.sqrt(len(obj[2])/np.pi)
            if name!="truth":
                row[name+"_distance"] = distance(gt[i],obj)
        objects.append(row)
    for i,j in sorted(graph(gt)):
        row = dict(image=key,i=i,j=j,reference=gap(gt[i],gt[j]))
        for name,bank in (("disk",disks),("refined",refined)):
            row[name] = gap(bank[links[i]],bank[links[j]])-row["reference"]
        edges[i,j] = row
    return objects,edges


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    train,labels,rows,objects = [],[],[],[]
    refs,edges,errors = {},{},{}
    with zipfile.ZipFile(BASE/"pcb9.zip") as z:
        coco = json.loads(z.read("annotations/coco_annotation_pcb9.json"))
        for group in ("tune","query"):
            box = REGIONS[group]
            for image in coco["images"]:
                key = image["id"]
                im = np.asarray(layer(z,image).crop(box))
                disks,*banks = candidates(im,group,key)
                X,refined = features(im,disks,banks)
                if group=="tune":
                    gt,_ = ground(coco,key,box)
                    positive = {j for _,j in evaluate(gt,disks)[0]}
                    train.extend(X)
                    labels.extend(int(j in positive) for j in range(len(X)))
                    continue
                variants = {"all":np.ones(len(X),bool)}
                for name,cols in BLOCKS.items():
                    variants[name] = models[name].predict_proba(X[:,cols])[:,1]>=.5
                gt,_ = ground(coco,key,box)
                refs[key] = gt
                obs,edges[key] = diagnostics(key,gt,disks,refined)
                objects.extend(obs)
                for name,keep in variants.items():
                    for mask,bank in (("disk",disks),("refined",refined)):
                        method = name+"_"+mask
                        row,e = score(key,method,gt,[d for d,k in zip(bank,keep) if k])
                        rows.append(row)
                        errors.setdefault(method,{}).update(e)
            if group=="tune":
                print("training",len(labels),sum(labels))
                models = fit(train,labels)
    write("objects",objects)
    write("edges",[e for group in edges.values() for e in group.values()])
    write("layers",rows)
    common = set.intersection(*(set(e) for e in errors.values()))
    summary = []
    for name,e in errors.items():
        def total(col):
            return sum(r[col] for r in rows if r["method"]==name)
        summary.append(dict(method=name,tp=total("tp"),pred=total("pred"),
                            f1=2*total("tp")/(total("pred")+total("labels")),
                            measured=len(e),edges=total("edges"),
                            mae=np.mean(np.abs(list(e.values()))),common=len(common),
                            paired=np.mean([abs(e[k]) for k in sorted(common)]) if common else None))
    write("ablation",summary)
    paired = []
    for a,b in ((33,14),(18,15)):
        match = sites(refs[a],refs[b])
        for (i,j),r in edges[a].items():
            if i not in match or j not in match:
                continue
            s = edges[b].get(tuple(sorted((match[i],match[j]))))
            if s:
                paired.append(dict(first=a,second=b,i=i,j=j,u=match[i],v=match[j],
                                   **{f"{n}_{side}":row[n] for side,row in (("first",r),("second",s))
                                      for n in ("reference","disk","refined")}))
        subset = [r for r in paired if r["first"]==a]
        print(a,b,len(match),len(subset))
        for key,side in ((a,"first"),(b,"second")):
            if subset:
                print(key,*[round(np.mean([abs(r[f"{n}_{side}"]) for r in subset]),3)
                            for n in ("disk","refined")])
    if paired:
        write("paired",paired)
    for key in refs:
        obs = [r for r in objects if r["image"]==key]
        if obs:
            print(key,len(obs),sum(r["changed"] for r in obs),
                  *[round(np.mean([r[c] for r in obs]),3) for c in list(obs[0])[3:]],
                  *[round(np.mean([r[n] for r in edges[key].values()]),3)
                    for n in ("disk","refined")])


if __name__=="__main__":
    main()
