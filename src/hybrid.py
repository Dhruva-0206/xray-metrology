"""Exploratory PCB9 gap evaluation using cached one-shot SAM 3 masks."""
import csv
import json
import zipfile
from collections import Counter
from itertools import combinations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.pcb_localize import classical, segments, evaluate
from src.sam3_negative import BASE, DEST, SIZE, REGIONS, tiles, layer
from src.sam3_negative_score import ground

OUT = BASE/"outputs/hybrid_v1"


def candidates(im, group, key):
    h,w = im.shape
    padded = np.pad(im,32,mode="reflect")
    banks = [[],[],[],[]]
    for n,(x,y) in enumerate(tiles(w,h)):
        def collect(bank,masks):
            for mask in masks:
                obj = segments(mask,x,y)
                if obj and 16<=obj[0]<w-16 and 16<=obj[1]<h-16:
                    bank.append(obj)

        collect(banks[0],classical(padded[y+32:y+224,x+32:x+224]))
        with np.load(DEST/f"{group}_{key}_{n}.npz") as z:
            if tuple(int(z[k]) for k in ("image","x","y")) != (key,x,y):
                raise ValueError("Tile mismatch")
            for i,bank in enumerate(banks[1:]):
                name = f"s{i}_k1_n0"
                bits = z[name+"_m"][z[name+"_s"]>.5]
                collect(bank,np.unpackbits(bits,axis=1).reshape(len(bits),SIZE,SIZE))
    return banks


def fuse(disk,votes):
    counts = Counter(p for mask in votes for p in mask)
    consensus = {p for p,n in counts.items() if n>=2}
    return (*disk[:2],consensus or disk[2])


def features(im,disks,banks):
    votes = [[] for _ in disks]
    for bank in banks:
        pairs,_ = evaluate(disks,bank)
        for i,j in pairs:
            votes[i].append(bank[j][2])
    y,x = np.mgrid[-15:16,-15:16]
    r = np.hypot(x,y)
    rows = []
    for (u,v,_),masks in zip(disks,votes):
        a,b = round(u),round(v)
        patch = im[b-15:b+16,a-15:a+16]
        core,ring,bg = patch[r<=4],patch[(r>=6)&(r<=9)],patch[r>=12]
        rows.append([core.mean()-ring.mean(),ring.mean()-bg.mean(),
                     core.std(),ring.std(),bg.std(),len(masks)])
    return np.asarray(rows),[fuse(d,m) for d,m in zip(disks,votes)]


def graph(objects):
    return {(i,j) for i,j in combinations(range(len(objects)),2)
            if 0 < np.hypot(objects[i][0]-objects[j][0],objects[i][1]-objects[j][1]) <= 40}


def gap(a,b):
    # Signed separation of unit pixel footprints projected on the center line.
    axis = np.subtract(b[:2],a[:2]).astype(float)
    axis /= np.linalg.norm(axis)

    def projection(obj):
        p = np.fromiter(obj[2],dtype=int)
        return (p%4096)*axis[0]+(p//4096)*axis[1]

    return float(projection(b).min()-projection(a).max()-abs(axis).sum())


def score(key,name,gt,objects):
    pairs,m = evaluate(gt,objects)
    links = dict(pairs)
    edges = graph(objects)
    refs = graph(gt)
    errors = {}
    for i,j in sorted(refs):
        if i in links and j in links and tuple(sorted((links[i],links[j]))) in edges:
            errors[key,i,j] = gap(objects[links[i]],objects[links[j]])-gap(gt[i],gt[j])
    return dict(image=key,method=name,labels=len(gt),pred=len(objects),tp=len(pairs),
                iou_sum=sum(m[p] for p in pairs),refs=len(refs),edges=len(edges),
                measured=len(errors)),errors


def save(file,rows):
    with (OUT/file).open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    rows,errors,train,labels = [],{},[],[]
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
                    positives = {j for i,j in evaluate(gt,disks)[0]}
                    labels.extend(int(j in positives) for j in range(len(disks)))
                    train.extend(X)
                    continue
                keep = model.predict_proba(X)[:,1]>=.5 if len(X) else []
                methods = dict(disk=disks, A=banks[0], B=banks[1], C=banks[2], refined=refined,
                               filtered=[d for d,k in zip(disks,keep) if k],
                               hybrid=[d for d,k in zip(refined,keep) if k])
                gt,_ = ground(coco,key,box)
                for name,objects in methods.items():
                    row,e = score(key,name,gt,objects)
                    rows.append(row)
                    errors.setdefault(name,{}).update(e)
            if group=="tune":
                print("Training",len(labels),sum(labels))
                model = make_pipeline(StandardScaler(),LogisticRegression(class_weight="balanced",
                                                                          max_iter=1000))
                model.fit(train,labels)
    save("layers.csv",rows)
    save("errors.csv",[dict(image=k[0],first=k[1],second=k[2],
                            **{n:e.get(k) for n,e in errors.items()})
                       for k in sorted(set().union(*errors.values()))])
    common = sorted(set.intersection(*(set(e) for e in errors.values())))
    summary = []
    for name,e in errors.items():
        def total(col):
            return sum(row[col] for row in rows if row["method"]==name)
        v = np.array(list(e.values()))
        summary.append(dict(method=name,pred=total("pred"),tp=total("tp"),
                            f1=2*total("tp")/(total("labels")+total("pred")),
                            iou=total("iou_sum")/max(total("tp"),1),
                            refs=total("refs"),edges=total("edges"),matched=len(v),
                            bias=v.mean(),mae=abs(v).mean(),p90=np.percentile(abs(v),90),
                            common=len(common),common_mae=np.mean([abs(e[k]) for k in common])))
    save("summary.csv",summary)
    for a,b in [("disk","refined"),("filtered","hybrid")]:
        keys = errors[a].keys() & errors[b].keys()
        print(a,b,len(keys),*[np.mean([abs(errors[n][k]) for k in keys]) for n in (a,b)])


if __name__=="__main__":
    main()
