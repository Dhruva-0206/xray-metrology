"""Read-only PCB9 metadata and label audit. No bulk extraction."""
import csv
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

BASE = Path(__file__).resolve().parents[1]
OUT = BASE/"outputs/segpcbx_audit"
RAW = "raw_projection_files/PCB1_772023"
REC = "aligned_reconstructed_tif_files/Top_Xilinx_chip"


def issues(a,w,h):
    x,y,b,d = a["bbox"]
    errors = []
    if not (0<=x<x+b<=w+.01 and 0<=y<y+d<=h+.01):
        errors.append("box")
    if a["area"]<=0:
        errors.append("area")
    if not isinstance(a["segmentation"],list) or not a["segmentation"]:
        return errors+["missing"]
    for p in a["segmentation"]:
        if len(p)<6 or len(p)%2:
            errors.append("invalid")
            continue
        xy = np.array(p).reshape(-1,2)
        if not np.isfinite(xy).all() or (xy<0).any() or (xy>[w,h]).any():
            errors.append("bounds")
        if np.any(xy < [x-.1,y-.1]) or np.any(xy > [x+b+.1,y+d+.1]):
            errors.append("outside_box")
    return sorted(set(errors))


def main():
    OUT.mkdir(exist_ok=True)
    with zipfile.ZipFile(BASE/"pcb9.zip") as z:
        names = z.namelist()
        print("Members",len(names),"duplicates",len(names)-len(set(names)))
        def read(name):
            with Image.open(io.BytesIO(z.read(name))) as im:
                return np.asarray(im)
        for prefix, digits in ((RAW,5),(REC,4)):
            ids = sorted(int(m[1]) for name in names
                         if (m:=re.fullmatch(prefix+r"(\d+)\.tif",name)))
            print(prefix,len(ids),ids[0],ids[-1],"missing",sorted(set(range(ids[0],ids[-1]+1))-set(ids))[:10])
            for n in (ids[0],ids[len(ids)//2],ids[-1]):
                a = read(f"{prefix}{n:0{digits}}.tif")
                print(n,a.shape,a.dtype,a.min(),a.max())
        log = [line.split() for line in z.read(RAW+".pcp").decode("latin1").splitlines()
               if line[:1].isdigit()]
        print("angles",len(log),log[0][:2],log[-1][:2],"shifts",sorted(set(int(r[9]) for r in log)))
        for ext,pattern in [(".pca","FDD|FOD|Magnification|VoxelSizeX|NumberImages|PixelsizeX"),
                            (".pcr","StartImage|LastImage|Volume_Size.|VoxelSizeRec")]:
            print([s for s in z.read(RAW+ext).decode("latin1").splitlines()
                   if re.match("("+pattern+")=",s)])
        coco = json.loads(z.read("annotations/coco_annotation_pcb9.json"))
        anns = coco["annotations"]
        cats = {c["id"]:c["name"] for c in coco["categories"]}
        images = {r["id"]:r for r in coco["images"]}
        assert len(images)==len(coco["images"]) and len(set(a["id"] for a in anns))==len(anns)
        assert all(a["image_id"] in images and a["category_id"] in cats for a in anns)
        print("class totals",Counter(cats[a["category_id"]] for a in anns))
        print("crowd",sum(a.get("iscrowd",0) for a in anns))
        deviations, centers = [], {}
        for ann in anns:
            x,y,b,h = ann["bbox"]
            points = np.concatenate([np.array(p).reshape(-1,2) for p in ann["segmentation"]])
            rect = np.r_[points.min(0),points.max(0)]
            deviations.append(np.max(abs(rect-[x,y,x+b,y+h])))
            if ann["category_id"]==1:
                centers.setdefault(ann["image_id"],[]).append([x+b/2,y+h/2])
        print("box edge deviations median p95 max",np.percentile(deviations,[50,95,100]),
              "above 1px",sum(v>1 for v in deviations))
        print("above 1px by class",Counter(cats[r["category_id"]] for r,v in zip(anns,deviations) if v>1),
              "max solder deviation",max(v for v,r in zip(deviations,anns) if r["category_id"]==1))
        with (OUT/"deviations.csv").open("x",newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["id","class","max_box_edge_delta"])
            wr.writerows((r["id"],cats[r["category_id"]],v) for r,v in zip(anns,deviations))
        from scipy.spatial.distance import cdist
        for i,j in [(14,33),(15,18)]:
            dist = cdist(centers[i],centers[j])
            print("near-repeat",i,j,"mutual nearest within 5 px",
                  sum(dist[r,c]<=5 and dist[:,c].argmin()==r for r,c in enumerate(dist.argmin(1))))
        rows, flags, sizes = [],[],[]
        sheet = Image.new("RGB",(1200,840))
        for i,(key,r) in enumerate(images.items()):
            name = r["file_name"]
            im = Image.open(io.BytesIO(z.read("layer_images/"+name))).convert("RGB")
            w,h = im.size
            assert (w,h)==(r["width"],r["height"])
            n = int(name[-8:-4])
            a = read(f"{REC}{n:04}.tif")
            corr = None
            if a.shape==(h,w):
                corr = np.corrcoef(a.ravel(),np.asarray(im.convert("L")).ravel())[0,1]
            d = ImageDraw.Draw(im)
            counts = Counter()
            for ann in anns:
                if ann["image_id"]!=key:
                    continue
                cat = cats[ann["category_id"]]
                counts[cat]+=1
                for issue in issues(ann,w,h):
                    flags.append((name,ann["id"],cat,issue))
                if cat=="Solder Balls":
                    sizes.append(ann["bbox"][2:])
                    for p in ann["segmentation"]:
                        if len(p)>=6 and len(p)%2==0:
                            d.polygon(p,outline="#00eac0",width=4)
            print(name,im.size,"TIFF",a.shape,"correlation",corr,"solder",counts["Solder Balls"])
            rows.append(dict(name=name,idx=n,corr=corr,**{c:counts[c] for c in cats.values()}))
            im.thumbnail((396,390))
            x,y = (i%3)*400,(i//3)*420
            sheet.paste(im,(x,y+22))
            ImageDraw.Draw(sheet).text((x+3,y+3),f"{name}  |  {counts['Solder Balls']} solder labels")
        sheet.save(OUT/"final_layers.png")
        print("box width/height p10 median p90",np.percentile(sizes,[10,50,90],axis=0))
        print("flagged",len(set(v[1] for v in flags)),Counter(v[-1] for v in flags))
        with (OUT/"final_layers.csv").open("x",newline="") as f:
            wr = csv.DictWriter(f,fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
        with (OUT/"final_flags.csv").open("x",newline="") as f:
            csv.writer(f).writerows([("file","id","class","issue"),*flags])


if __name__=="__main__":
    main()
