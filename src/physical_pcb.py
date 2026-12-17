"""PCB9 extended right-side field and depth transfer. No bridge labels."""
import io
import json
import zipfile

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from src.audit_segpcbx import REC
from src.depth import fit, sites
from src.hybrid import REGIONS, classical, evaluate, features, gap, ground, layer, segments, tiles
from src.physical_fics import BASE, OUT, save

LEFT = 864


def detect(im):
    h,w = im.shape
    padded = np.pad(im,((32,160),(32,160)),mode="reflect")
    objects = []
    for x,y in tiles(w,h):
        for mask in classical(padded[y+32:y+224,x+32:x+224]):
            obj = segments(mask,x,y)
            if obj and 16<=obj[0]<w-16 and 16<=obj[1]<h-16:
                objects.append(obj)
    return objects


def train(z,coco):
    rows,labels = [],[]
    for r in coco["images"]:
        box = REGIONS["tune"]
        im = np.asarray(layer(z,r).crop(box))
        gt,_ = ground(coco,r["id"],box)
        disks = detect(im)
        positive = {j for _,j in evaluate(gt,disks)[0]}
        labels.extend(int(j in positive) for j in range(len(disks)))
        rows.extend(features(im,disks,[])[0])
    if (len(labels),sum(labels))!=(169,42):
        raise ValueError("Training cohort changed")
    return fit(rows,labels)["intensity"]


def filtered(im,model):
    disks = detect(im)
    if not disks:
        return [],[]
    x,_ = features(im,disks,[])
    return disks,[o for o,p in zip(disks,model.predict_proba(x[:,:5])[:,1]) if p>=.5]


def edges(objects):
    if not objects:
        return set()
    points = [o[:2] for o in objects]
    return {(i,j) for i,j in cKDTree(points).query_pairs(40) if points[i]!=points[j]}


def matched(gt,pred):
    links = dict(evaluate(gt,pred)[0])
    proposed = edges(pred)
    valid = {}
    for i,j in sorted(edges(gt)):
        if i in links and j in links:
            pair = tuple(sorted((links[i],links[j])))
            if pair in proposed:
                valid[i,j] = pair
    return links,proposed,valid


def image(z,n):
    with Image.open(io.BytesIO(z.read(f"{REC}{n:04}.tif"))) as im:
        return np.asarray(im)[:,LEFT:]


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    rows,measurements,depth,drifts = [],[],[],[]
    with zipfile.ZipFile(BASE/"pcb9.zip") as z:
        coco = json.loads(z.read("annotations/coco_annotation_pcb9.json"))
        model = train(z,coco)
        for r in coco["images"]:
            n = int(r["file_name"][-8:-4])
            im = np.asarray(layer(z,r))[:,LEFT:]
            gt,_ = ground(coco,r["id"],(LEFT,0,r["width"],r["height"]))
            for name,pred in zip(("disk","intensity"),filtered(im,model)):
                links,proposed,valid = matched(gt,pred)
                rows.append(dict(index=n,model=name,labels=len(gt),pred=len(pred),tp=len(links),
                                 refs=len(edges(gt)),proposed=len(proposed),matched=len(valid)))
                for (i,j),(u,v) in valid.items():
                    truth = gap(gt[i],gt[j])
                    measurements.append(dict(index=n,model=name,i=i,j=j,reference=truth,
                                             error=gap(pred[u],pred[v])-truth))
            for delta in (0,-1,1,-4,4):
                raw = image(z,n+delta)
                corr = np.corrcoef(im.ravel(),raw.ravel())[0,1] if delta==0 else None
                if corr is not None and corr<.999:
                    raise ValueError("Aligned image mismatch")
                _,other = filtered((raw//256).astype("uint8"),model)
                pairs = edges(other)
                mapping = sites(pred,other,5)
                count = 0
                for (i,j),(u,v) in valid.items():
                    if u not in mapping or v not in mapping:
                        continue
                    a,b = mapping[u],mapping[v]
                    if tuple(sorted((a,b))) not in pairs:
                        continue
                    drifts.append(dict(index=n,delta=delta,i=i,j=j,
                                       drift=gap(other[a],other[b])-gap(pred[u],pred[v])))
                    count += 1
                depth.append(dict(index=n,delta=delta,corr=corr,eligible=len(valid),retained=count))
            print(n,rows[-1],flush=True)
    for name,table in (("localization",rows),("gaps",measurements),("depth",depth),("drift",drifts)):
        save(OUT/f"pcb_{name}.csv",table)


if __name__=="__main__":
    main()
