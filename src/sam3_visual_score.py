"""Audit all four fixed-strip prompt conditions on identical query regions."""
import csv
import json
import zipfile
import numpy as np
from PIL import Image, ImageDraw
from src.pcb_localize import segments, evaluate
from src.sam3_visual import BASE, OUT, DEST, SHOTS, SIZE, TOP, WINDOWS, tiles, layer, query_masks, exemplars
from src.sam3_compare import summarize,read

CUTS = (.5,.1)


def masks(z,k):
    scores = z[f"s{k}"]
    raw = np.unpackbits(z[f"m{k}"],axis=1).reshape(len(scores),SIZE+TOP,SIZE)
    return scores,raw


def save(name,rows):
    with (DEST/name).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def main():
    rows,controls,manifest,objects = [],[],[],[]
    sheet = Image.new("RGB",(6*256,4*532))
    l,t,r,b = WINDOWS["query"]
    w,h = r-l,b-t
    def inside(u,v):
        return 16<=u<w-16 and 16<=v<h-16
    with zipfile.ZipFile(BASE/"pcb9.zip") as z:
        a = json.loads(z.read("annotations/coco_annotation_pcb9.json"))
        _,boxes = exemplars(z,a)
        for j,img in enumerate(a["images"]):
            key = img["id"]
            roi = layer(z,img).crop((l,t,r,b))
            gt = []
            for ann in a["annotations"]:
                if ann["image_id"]!=key or ann["category_id"]!=1:
                    continue
                xx,yy,bw,bh = ann["bbox"]
                cx,cy = xx+bw/2-l,yy+bh/2-t
                if inside(cx,cy):
                    canvas = Image.new("1",(w,h))
                    for poly in ann["segmentation"]:
                        ImageDraw.Draw(canvas).polygon([(u-l,v-t) for u,v in zip(poly[::2],poly[1::2])],fill=1)
                    yy,xx = np.nonzero(canvas)
                    gt.append((cx,cy,set((yy*4096+xx).tolist())))
            preds = {(k,c):[] for k in SHOTS for c in CUTS}
            for n,(x,y) in enumerate(tiles(w,h)):
                manifest.append((key,l+x,t+y,SIZE))
                with np.load(DEST/f"{key}_{n}.npz") as data:
                    assert (int(data["image"]),int(data["x"]),int(data["y"]))==(key,x,y)
                    for k in SHOTS:
                        s,raw = masks(data,k)
                        hits = sum(any(m[int((y0+y1)/2),int((x0+x1)/2)] for m in raw[s>.5])
                                   for x0,y0,x1,y1 in boxes[:k])
                        controls.append(dict(image=key,tile=n,shots=k,max_score=float(data[f"max{k}"]),
                                             prompted_centers_hit=hits))
                        for i,mask in query_masks(raw):
                            obj = segments(mask,x,y)
                            if obj and inside(*obj[:2]):
                                for c in CUTS:
                                    if s[i]>c:
                                        preds[k,c].append(obj)
            for (k,c),pred in preds.items():
                pairs,matrix = evaluate(gt,pred)
                rows.append(dict(image=key,shots=k,confidence=c,labels=len(gt),pred=len(pred),
                                 tp=len(pairs),fp=len(pred)-len(pairs),fn=len(gt)-len(pairs),
                                 iou_sum=sum(matrix[u,v] for u,v in pairs)))
                if c==.5:
                    pic = roi.point(lambda v:(v-55)*3).convert("RGB")
                    d = ImageDraw.Draw(pic)
                    matched = {v for _,v in pairs}
                    for u,v,_ in gt:
                        d.ellipse((u-12,v-12,u+12,v+12),outline="cyan",width=2)
                    for i,(u,v,_) in enumerate(pred):
                        objects.append(dict(image=key,shots=k,x=u,y=v,matched=int(i in matched)))
                        d.ellipse((u-8,v-8,u+8,v+8),outline="lime" if i in matched else "orange",width=3)
                    pos = (256*j,532*SHOTS.index(k))
                    sheet.paste(pic.resize((256,512)),(pos[0],pos[1]+20))
                    ImageDraw.Draw(sheet).text(pos,f"ID {key}   boxes {k}   matched {len(pairs)}/{len(gt)}")
    expected = [(int(r["image"]),int(r["x"]),int(r["y"]),int(r["size"]))
                for r in read("classical","tiles.csv") if r["region"]=="query"]
    assert expected==manifest and len(set(manifest))==192
    summary = []
    for k in SHOTS:
        ctl = [r for r in controls if r["shots"]==k]
        print("Boxes",k,"median max",np.median([r["max_score"] for r in ctl]),
              "prompt hits",sum(r["prompted_centers_hit"] for r in ctl),"/",len(ctl)*k)
        for c in CUTS:
            v = summarize([r for r in rows if r["shots"]==k and r["confidence"]==c])
            assert v["labels"]==267
            summary.append(dict(shots=k,confidence=c,**v))
    save("summary.csv",summary)
    save("layers.csv",rows)
    save("controls.csv",controls)
    if objects:
        save("objects.csv",objects)
    sheet.save(DEST/"all.png")
    sheet.resize((768,1064)).save(DEST/"preview.png")


if __name__=="__main__":
    main()
