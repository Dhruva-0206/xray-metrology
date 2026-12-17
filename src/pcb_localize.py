"""Native-scale PCB9 localization pilot with spatially separated windows."""
import csv
import io
import json
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import linear_sum_assignment

BASE = Path(__file__).resolve().parents[1]
OUT = BASE/"outputs/localize_v1"
# Same windows at every depth. 192px gap, no shared pixels.
WINDOWS = {"support":(288,640,672,1664),"query":(864,640,1376,1664)}
SIZE = 192


def tiles(width,height):
    # Each central ownership region is disjoint, even at tile seams.
    for y in range(0,height,128):
        for x in range(0,width,128):
            yield x-32,y-32


def segments(mask,x,y):
    yy,xx = np.nonzero(mask)
    if not len(xx) or not (32<=xx.mean()<160 and 32<=yy.mean()<160):
        return None
    return (xx.mean()+x,yy.mean()+y,set(((yy+y)*4096+xx+x).tolist()))


def classical(im):
    a = np.asarray(im,dtype=float)
    score = gaussian_filter(a,4)-gaussian_filter(a,10)
    y,x = np.indices(score.shape)
    for v,u in np.argwhere((score==maximum_filter(score,17)) & (score>=7)):
        yield (x-u)**2+(y-v)**2<=100


def load_sam():
    import torch
    from transformers import Sam3Model,Sam3Processor
    cache = BASE/".cache/sam3"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = Sam3Processor.from_pretrained(cache,local_files_only=True)
    model = Sam3Model.from_pretrained(cache,local_files_only=True).to(device).eval()
    print("Loaded SAM 3",torch.__version__,device,flush=True)

    @torch.inference_mode()
    def infer(im):
        rgb = Image.fromarray(np.clip((np.asarray(im,dtype=float)-55)*3,0,255).astype("uint8")).convert("RGB")
        inputs = processor(images=rgb,text="solder ball",return_tensors="pt").to(device)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=device=="cuda"):
            output = model(**inputs)
        batch = processor.post_process_instance_segmentation(
            output,threshold=.5,mask_threshold=.5,target_sizes=inputs["original_sizes"].tolist())
        masks = batch[0]["masks"]
        if len(masks)==0:
            return np.empty((0,im.height,im.width),dtype=bool)
        if tuple(masks.shape[1:])!=(im.height,im.width):
            raise ValueError("Unexpected mask resolution")
        return masks.bool().cpu().numpy()
    return infer


def evaluate(gt, pred):
    matrix = np.zeros((len(gt),len(pred)))
    for i,(gx,gy,g) in enumerate(gt):
        for j,(px,py,p) in enumerate(pred):
            if abs(px-gx)<SIZE and abs(py-gy)<SIZE:
                matrix[i,j] = len(g & p)/len(g | p)
    r,c = linear_sum_assignment(-(matrix+(matrix>=.5)*(min(matrix.shape)+1)))
    matches = [(i,j) for i,j in zip(r,c) if matrix[i,j]>=.5]
    return matches,matrix


def main():
    import sys
    sam = "--sam3" in sys.argv
    model = load_sam() if sam else classical
    if sam and "--probe" in sys.argv:
        with zipfile.ZipFile(BASE/"pcb9.zip") as z:
            pic = Image.open(io.BytesIO(z.read("layer_images/pcb9_layer1_top1092.png"))).convert("L")
            print("Probe masks",model(pic.crop((960,992,1152,1184))).shape)
        return
    dest = OUT/("sam3" if sam else "classical")
    if sam:
        print("Probe masks",model(Image.new("L",(SIZE,SIZE))).shape,flush=True)
    dest.mkdir(parents=True,exist_ok=False)
    rows, manifest = [],[]
    sheet = Image.new("RGB",(6*256,512))
    with zipfile.ZipFile(BASE/"pcb9.zip") as z:
        a = json.loads(z.read("annotations/coco_annotation_pcb9.json"))
        for k,r in enumerate(a["images"]):
            im = Image.open(io.BytesIO(z.read("layer_images/"+r["file_name"]))).convert("L")
            for region,box in WINDOWS.items():
                l,t,bottom_x,bottom_y = box
                roi = im.crop(box)
                w,h = roi.size
                def inside(cx,cy):
                    return 16<=cx<w-16 and 16<=cy<h-16
                pred,gt = [],[]
                for x,y in tiles(w,h):
                    # Mirror padding uses pixels only from this spatial group.
                    tile = Image.fromarray(np.pad(np.asarray(roi),32,mode="reflect")[y+32:y+224,x+32:x+224])
                    assert tile.size==(SIZE,SIZE)
                    manifest.append(dict(image=r["id"],region=region,x=x+l,y=y+t,size=SIZE))
                    for mask in model(tile):
                        obj = segments(mask,x,y)
                        if obj and inside(*obj[:2]):
                            pred.append(obj)
                for ann in a["annotations"]:
                    if ann["image_id"]!=r["id"] or ann["category_id"]!=1:
                        continue
                    xx,yy,bw,bh = ann["bbox"]
                    cx,cy = xx+bw/2-l,yy+bh/2-t
                    if inside(cx,cy):
                        canvas = Image.new("1",(w,h))
                        for poly in ann["segmentation"]:
                            ImageDraw.Draw(canvas).polygon([(u-l,v-t) for u,v in zip(poly[::2],poly[1::2])],fill=1)
                        yy,xx = np.nonzero(canvas)
                        gt.append((cx,cy,set((yy*4096+xx).tolist())))
                print("Image",r["id"],region,"predictions",len(pred),flush=True)
                pairs,matrix = evaluate(gt,pred)
                rows.append(dict(image=r["id"],region=region,labels=len(gt),pred=len(pred),tp=len(pairs),
                                 fp=len(pred)-len(pairs),fn=len(gt)-len(pairs),
                                 iou_sum=sum(matrix[i,j] for i,j in pairs)))
                if region=="query":
                    pic = roi.point(lambda v: (v-55)*3).convert("RGB")
                    draw = ImageDraw.Draw(pic)
                    for objects,color,radius in [(gt,"cyan",12),(pred,"orange",8)]:
                        for u,v,_ in objects:
                            draw.ellipse((u-radius,v-radius,u+radius,v+radius),outline=color,width=2)
                    sheet.paste(pic.resize((256,512)),(256*k,0))
    for name,items in [("metrics",rows),("tiles",manifest)]:
        with (dest/(name+".csv")).open("x",newline="") as f:
            wr = csv.DictWriter(f,fieldnames=items[0])
            wr.writeheader()
            wr.writerows(items)
    sheet.save(dest/"query.png")
    for region in WINDOWS:
        print(region,{key:sum(row[key] for row in rows if row["region"]==region)
                      for key in ("labels","pred","tp","fp","fn","iou_sum")})


if __name__=="__main__":
    main()
