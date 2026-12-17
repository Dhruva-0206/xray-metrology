"""Descriptive error audit. Unmatched centers on other labeled components."""
import csv
import json
import zipfile
import numpy as np
from PIL import Image, ImageDraw
from src.sam3_visual_score import DEST, BASE, WINDOWS, save, SHOTS
from src.sam3_compare import summarize


def main():
    with (DEST/"objects.csv").open() as f:
        objects = list(csv.DictReader(f))
    with (DEST/"layers.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if float(r["confidence"])==.5]
    with zipfile.ZipFile(BASE/"pcb9.zip") as z:
        a = json.loads(z.read("annotations/coco_annotation_pcb9.json"))
    masks = {}
    for r in a["images"]:
        for c in (1,4,5,6):
            pic = Image.new("1",(r["width"],r["height"]))
            draw = ImageDraw.Draw(pic)
            for ann in a["annotations"]:
                if ann["image_id"]==r["id"] and ann["category_id"]==c:
                    for poly in ann["segmentation"]:
                        draw.polygon(poly,fill=1)
            masks[r["id"],c] = np.asarray(pic)
    l,t,_,_ = WINDOWS["query"]
    out = []
    for k in SHOTS:
        fp = [r for r in objects if int(r["shots"])==k and int(r["matched"])==0]
        subset = [r for r in rows if int(r["shots"])==k]
        assert len(fp)==summarize(subset)["fp"]
        counts = {}
        for c,name in [(1,"solder"),(4,"pad"),(5,"trace"),(6,"via")]:
            counts[name] = sum(int(masks[int(r["image"]),c][t+round(float(r["y"])),l+round(float(r["x"]))]) for r in fp)
        print(k,"unmatched",len(fp),counts)
        out.append(dict(shots=k,fp=len(fp),**counts))
    save("overlaps.csv",out)


if __name__=="__main__":
    main()
