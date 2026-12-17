"""Lock support-optimal confidence before evaluating fixed query windows."""
import csv
import json
import zipfile
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
from src.pcb_localize import evaluate, segments
from src.sam3_negative import BASE, DEST, SIZE, REGIONS, CUTS, SHOTS, designs, tiles
from src.sam3_compare import summarize, read


def save(name,rows):
    with (DEST/name).open("w",newline="") as f:
        wr = csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)


def ground(a,key,box):
    l,t,r,b = box
    w,h = r-l,b-t
    gt = []
    negative = {i:Image.new("1",(w,h)) for i in (4,6)}
    for obj in a["annotations"]:
        c = obj["category_id"]
        if obj["image_id"]!=key or c not in (1,4,6):
            continue
        x,y,bw,bh = obj["bbox"]
        cx,cy = x+bw/2-l,y+bh/2-t
        if c==1 and not (16<=cx<w-16 and 16<=cy<h-16):
            continue
        pic = Image.new("1",(w,h)) if c==1 else negative[c]
        for poly in obj["segmentation"]:
            ImageDraw.Draw(pic).polygon([(u-l,v-t) for u,v in zip(poly[::2],poly[1::2])],fill=1)
        if c==1:
            yy,xx = np.nonzero(pic)
            gt.append((cx,cy,set((yy*4096+xx).tolist())))
    return gt,{i:np.asarray(v) for i,v in negative.items()}


def metric(matrix,scores,centers,neg,cut):
    ids = np.flatnonzero(scores>cut)
    m = matrix[:,ids]
    r,c = linear_sum_assignment(-(m+(m>=.5)*(min(m.shape)+1)))
    ok = m[r,c]>=.5
    matches = set(ids[c[ok]])
    fp = [centers[i] for i in ids if i not in matches]
    return dict(labels=len(matrix),pred=len(ids),tp=len(matches),fp=len(fp),fn=len(matrix)-len(matches),
                iou_sum=m[r[ok],c[ok]].sum(),
                via=sum(int(neg[6][y,x]) for x,y in fp),pad=sum(int(neg[4][y,x]) for x,y in fp))


def score(group,lock=None):
    assert (lock is None)==(group=="tune")
    with zipfile.ZipFile(BASE/"pcb9.zip") as z:
        a = json.loads(z.read("annotations/coco_annotation_pcb9.json"))
    box = REGIONS[group]
    l,t,r,b = box
    w,h = r-l,b-t
    results,manifest = [],[]
    for image in a["images"]:
        key = image["id"]
        gt,negative = ground(a,key,box)
        preds = {name:[] for name,_,_ in designs()}
        for n,(x,y) in enumerate(tiles(w,h)):
            manifest.append((key,l+x,t+y,SIZE))
            with np.load(DEST/f"{group}_{key}_{n}.npz") as z:
                assert (int(z["image"]),int(z["x"]),int(z["y"]))==(key,x,y)
                for name in preds:
                    s = z[name+"_s"]
                    masks = np.unpackbits(z[name+"_m"],axis=1).reshape(len(s),SIZE,SIZE)
                    for confidence,mask in zip(s,masks):
                        obj = segments(mask,x,y)
                        if obj and 16<=obj[0]<w-16 and 16<=obj[1]<h-16:
                            preds[name].append((float(confidence),obj))
        for name,items in preds.items():
            seed,k,mode = (int(v[1:]) for v in name.split("_"))
            scores = np.array([v for v,_ in items])
            centers = [(round(o[0]),round(o[1])) for _,o in items]
            matrix = evaluate(gt,[o for _,o in items])[1]
            settings = [(str(c),c) for c in CUTS] if lock is None else [
                ("fixed",.5),("tuned",lock[f"{k}_{mode}"])]
            for label,cut in settings:
                results.append(dict(image=key,order=seed,shots=k,negative=mode,setting=label,
                                    cut=cut,**metric(matrix,scores,centers,negative,cut)))
        print(group,key,flush=True)
    if group=="query":
        expected = [(int(r["image"]),int(r["x"]),int(r["y"]),int(r["size"]))
                    for r in read("classical","tiles.csv") if r["region"]=="query"]
        assert manifest==expected
    save(group+"_layers.csv",results)
    out = []
    for order,k,m,label in dict.fromkeys((r["order"],r["shots"],r["negative"],r["setting"]) for r in results):
        rows = [r for r in results if (r["order"],r["shots"],r["negative"],r["setting"])==(order,k,m,label)]
        v = summarize(rows)
        assert v["labels"]==(45 if group=="tune" else 267)
        out.append(dict(order=order,shots=k,negative=m,setting=label,cut=rows[0]["cut"],
                        **v,via=sum(r["via"] for r in rows),pad=sum(r["pad"] for r in rows)))
    save(group+"_orders.csv",out)
    return out


def choose(rows):
    # Shared threshold across support orders. Prefer the value nearest .50, then higher.
    lock = {}
    for k in SHOTS:
        for m in (0,1):
            scores = {}
            for c in CUTS:
                sub = [r for r in rows if (r["shots"],r["negative"],r["cut"])==(k,m,c)]
                assert len(sub)==3
                scores[c] = np.mean([r["f1"] for r in sub])
            lock[f"{k}_{m}"] = max(CUTS,key=lambda c:(scores[c],-abs(round(20*c)-10),c))
    return lock


def main():
    import sys
    path = DEST/"thresholds.json"
    if "--tune" in sys.argv:
        if path.exists():
            raise FileExistsError(path)
        lock = choose(score("tune"))
        with path.open("x") as f:
            json.dump(lock,f,indent=2)
        print(lock)
        return
    rows = score("query",json.loads(path.read_text()))
    summary = []
    for setting in ("fixed","tuned"):
        for k in SHOTS:
            for m in (0,1):
                sub = [r for r in rows if (r["shots"],r["negative"],r["setting"])==(k,m,setting)]
                values = [r["f1"] for r in sub]
                fields = ("tp","fp","fn","precision","recall","f1","via","pad")
                summary.append(dict(setting=setting,shots=k,negative=m,cut=sub[0]["cut"],
                    **{key:np.mean([r[key] for r in sub]) if all(r[key] is not None for r in sub) else None
                       for key in fields},low=min(values),high=max(values)))
    save("summary.csv",summary)


if __name__=="__main__":
    main()
