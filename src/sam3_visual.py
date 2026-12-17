"""SAM 3 visual prompts on a fixed support strip. No query boxes enter inference."""
import io
import json
import zipfile
import numpy as np
from PIL import Image, ImageDraw
from src.pcb_localize import BASE, OUT, SIZE, WINDOWS, tiles

DEST = OUT/"visual_v1"
IDS = (1889,1913,1905,1916,1907)
SHOTS = (0,1,3,5)
TOP = 48


def layer(z,r):
    return Image.open(io.BytesIO(z.read("layer_images/"+r["file_name"]))).convert("L")


def exemplars(z,coco):
    r = next(i for i in coco["images"] if i["id"]==15)
    source = layer(z,r)
    strip = Image.new("L",(SIZE,TOP),70)
    boxes = []
    for j,key in enumerate(IDS):
        ann = next(a for a in coco["annotations"] if a["id"]==key)
        assert ann["image_id"]==15 and ann["category_id"]==1
        x,y,w,h = ann["bbox"]
        u,v = round(x+w/2)-16,round(y+h/2)-16
        left,top,right,bottom = WINDOWS["support"]
        assert left<=u<=right-32 and top<=v<=bottom-32
        dx = 4+j*38
        strip.paste(source.crop((u,v,u+32,v+32)),(dx,6))
        boxes.append([x-u+dx,y-v+6,x-u+dx+w,y-v+6+h])
    return strip,boxes


def canvas(strip,tile):
    a = np.vstack([np.asarray(strip),tile])
    return Image.fromarray(np.clip((a.astype(float)-55)*3,0,255).astype("uint8")).convert("RGB")


def query_masks(masks):
    # Drop any mask whose center lies in the support strip before cropping.
    for j,m in enumerate(masks):
        y = np.nonzero(m)[0]
        if len(y) and y.mean()>=TOP:
            yield j,m[TOP:]


def main():
    import torch
    from transformers import Sam3Model,Sam3Processor
    cache = BASE/".cache/sam3"
    proc = Sam3Processor.from_pretrained(cache,local_files_only=True)
    net = Sam3Model.from_pretrained(cache,local_files_only=True).to("cuda").eval()
    print("Loaded",torch.cuda.get_device_name(),flush=True)
    DEST.mkdir(exist_ok=True)
    with zipfile.ZipFile(BASE/"pcb9.zip") as z, torch.inference_mode():
        a = json.loads(z.read("annotations/coco_annotation_pcb9.json"))
        strip,boxes = exemplars(z,a)
        print("Prompts",IDS,boxes,flush=True)
        for r in a["images"]:
            roi = layer(z,r).crop(WINDOWS["query"])
            padded = np.pad(np.asarray(roi),32,mode="reflect")
            for n,(x,y) in enumerate(tiles(*roi.size)):
                target = DEST/f"{r['id']}_{n}.npz"
                if target.exists():
                    continue
                im = canvas(strip,padded[y+32:y+224,x+32:x+224])
                args = proc(images=im,text="solder ball",return_tensors="pt").to("cuda")
                if r["id"]==14 and n==10:
                    preview = im.resize((576,720))
                    d = ImageDraw.Draw(preview)
                    for box in boxes:
                        d.rectangle([3*v for v in box],outline="cyan",width=2)
                    preview.save(DEST/"prompt.png")
                vision = net.get_vision_features(pixel_values=args.pop("pixel_values"))
                data = dict(x=x,y=y,image=r["id"])
                for k in SHOTS:
                    if k:
                        args = proc(images=im,input_boxes=[boxes[:k]],return_tensors="pt").to("cuda")
                        args.pop("pixel_values")
                        assert args["input_boxes"].shape==(1,k,4)
                    args.pop("original_sizes",None)
                    output = net(vision_embeds=vision,**args)
                    scores = output.pred_logits.sigmoid()
                    if output.presence_logits is not None:
                        scores = scores*output.presence_logits.sigmoid()
                    batch = proc.post_process_instance_segmentation(output,threshold=.1,mask_threshold=.5,
                                                                    target_sizes=[(im.height,im.width)])[0]
                    m = batch["masks"].bool().cpu().numpy()
                    data[f"max{k}"] = scores.max().item()
                    data[f"s{k}"] = batch["scores"].float().cpu().numpy()
                    data[f"m{k}"] = np.packbits(m.reshape(len(m),-1),axis=1) if len(m) else np.empty((0,5760),np.uint8)
                    if n==0:
                        print(r["id"],k,round(scores.max().item(),4),len(m),flush=True)
                    del output,batch
                temp = target.with_suffix(".tmp")
                with temp.open("wb") as f:
                    np.savez_compressed(f,**data)
                temp.replace(target)
                del vision
            print("Completed",r["id"],"peak MiB",torch.cuda.max_memory_allocated()/2**20,flush=True)


if __name__=="__main__":
    main()
