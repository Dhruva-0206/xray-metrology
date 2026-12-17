"""Two-way spatial transfer on PCB9, with a guard on the training side."""
import json
import zipfile

import numpy as np

from src.depth import fit
from src.hybrid import evaluate, features, gap, ground, layer
from src.physical_pcb import BASE, detect, edges, matched, save

CUT = 736
GUARD = 192


def region(x,left,training):
    if training:
        return x>=CUT+GUARD if left else x<CUT-GUARD
    return x<CUT if left else x>=CUT


def main(dest=BASE/"outputs/pcb_spatial_v3"):
    dest.mkdir(exist_ok=True,parents=True)
    rows,errors = [],[]
    with zipfile.ZipFile(BASE/"pcb9.zip") as z:
        coco = json.loads(z.read("annotations/coco_annotation_pcb9.json"))
        for left in (True,False):
            train,labels = [],[]
            for r in coco["images"]:
                im = np.asarray(layer(z,r))
                gt,_ = ground(coco,r["id"],(0,0,r["width"],r["height"]))
                gt = [o for o in gt if region(o[0],left,True)]
                disks = [d for d in detect(im) if region(d[0],left,True)]
                pos = {j for _,j in evaluate(gt,disks)[0]}
                train.extend(features(im,disks,[])[0])
                labels.extend(int(k in pos) for k in range(len(disks)))
            model = fit(train,labels)["intensity"]
            for r in coco["images"]:
                im = np.asarray(layer(z,r))
                gt,_ = ground(coco,r["id"],(0,0,r["width"],r["height"]))
                gt = [o for o in gt if region(o[0],left,False)]
                disks = [d for d in detect(im) if region(d[0],left,False)]
                x,_ = features(im,disks,[])
                keep = model.predict_proba(x[:,:5])[:,1]>=.5
                for name,objects in (("disk",disks),("intensity",[d for d,k in zip(disks,keep) if k])):
                    links,proposed,valid = matched(gt,objects)
                    side = "left" if left else "right"
                    rows.append(dict(side=side,image=r["id"],model=name,train=len(train),
                                     positives=sum(labels),labels=len(gt),pred=len(objects),tp=len(links),
                                     refs=len(edges(gt)),edges=len(proposed),matched=len(valid)))
                    for (i,j),(a,b) in valid.items():
                        err = gap(objects[a],objects[b])-gap(gt[i],gt[j])
                        errors.append(dict(side=side,image=r["id"],i=i,j=j,model=name,error=err))
            print("Test left",left,"training",len(train),sum(labels),flush=True)
    save(dest/"layers.csv",rows)
    save(dest/"errors.csv",errors)


if __name__=="__main__":
    main()
