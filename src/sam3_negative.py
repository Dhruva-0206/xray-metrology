"""PCB9 fixed-canvas robustness benchmark. No query labels are passed to SAM."""
import json
import zipfile
import numpy as np
from PIL import Image, ImageDraw
from src.sam3_visual import BASE, OUT, SIZE, WINDOWS, layer, canvas, tiles

DEST = OUT/"negative_v1"
TOP = 72
REGIONS = dict(tune=(288,1216,672,1728),query=WINDOWS["query"])
POOL = (1889,1890,1891,1903,1904,1905,1906,1907,1909,1911)
NEG = (2030,1936)
SETS = tuple(tuple(int(i) for i in np.random.default_rng(s).permutation(10)[:5])
             for s in (31801,31802,31803))
SHOTS = (1,3,5)
CUTS = tuple(i/20 for i in range(2,19))


def designs():
    for i,order in enumerate(SETS):
        for k in SHOTS:
            for neg in (0,1):
                yield f"s{i}_k{k}_n{neg}",list(order[:k])+([10,11] if neg else []),[1]*k+[0]*(2*neg)


def library(z,coco):
    source = layer(z,next(r for r in coco["images"] if r["id"]==15))
    strip = Image.new("L",(SIZE,TOP),70)
    boxes = []
    for j,key in enumerate(POOL+NEG):
        a = next(r for r in coco["annotations"] if r["id"]==key)
        assert a["category_id"]==([1]*10+[6,4])[j] and a["image_id"]==15
        x,y,w,h = a["bbox"]
        u,v = round(x+w/2)-15,round(y+h/2)-15
        assert 288<=u<=672-30 and 640<=v<=REGIONS["tune"][1]-30
        dx,dy = 1+32*(j%6),1+32*(j//6)
        strip.paste(source.crop((u,v,u+30,v+30)),(dx,dy))
        boxes.append([x-u+dx,y-v+dy,x-u+dx+w,y-v+dy+h])
    return strip,boxes


def prompts(proc,im,boxes):
    ready = {}
    for name,idx,labels in designs():
        p = proc(images=im,input_boxes=[[boxes[i] for i in idx]],input_boxes_labels=[labels],
                 return_tensors="pt")
        assert p["input_boxes_labels"].tolist()==[labels]
        p.pop("original_sizes",None)
        p.pop("pixel_values")
        ready[name] = p.to("cuda")
    return ready


def main(strip_only=False):
    import torch
    from transformers import Sam3Model,Sam3Processor
    cache = BASE/".cache/sam3"
    proc = Sam3Processor.from_pretrained(cache,local_files_only=True)
    net = Sam3Model.from_pretrained(cache,local_files_only=True).to("cuda").eval()
    regions = {"strip":(736,992,864,1632)} if strip_only else REGIONS
    DEST.mkdir(exist_ok=True)
    with zipfile.ZipFile(BASE/"pcb9.zip") as z,torch.inference_mode():
        a = json.loads(z.read("annotations/coco_annotation_pcb9.json"))
        strip,boxes = library(z,a)
        blank = canvas(strip,np.full((SIZE,SIZE),70,np.uint8))
        configs = prompts(proc,blank,boxes)
        preview = blank.crop((0,0,SIZE,TOP)).resize((768,288))
        d = ImageDraw.Draw(preview)
        for j,b in enumerate(boxes):
            d.rectangle([4*v for v in b],outline="cyan" if j<10 else "orange",width=2)
        if strip_only:
            configs = {k:v for k,v in configs.items() if k.endswith("_k1_n0")}
        else:
            preview.save(DEST/"library.png")
        print("Sets",SETS,"negatives",NEG,flush=True)
        for group,window in regions.items():
            for r in a["images"]:
                roi = layer(z,r).crop(window)
                padded = np.pad(np.asarray(roi),32,mode="reflect")
                for n,(x,y) in enumerate(tiles(*roi.size)):
                    path = DEST/f"{group}_{r['id']}_{n}.npz"
                    if path.exists():
                        continue
                    im = canvas(strip,padded[y+32:y+224,x+32:x+224])
                    inp = proc(images=im,text="visual",return_tensors="pt")
                    data = dict(image=r["id"],x=x,y=y)
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        vision = net.get_vision_features(pixel_values=inp["pixel_values"].cuda())
                        for name,args in configs.items():
                            result = net(vision_embeds=vision,**args)
                            batch = proc.post_process_instance_segmentation(result,threshold=.1,
                                    mask_threshold=.5,target_sizes=[(SIZE+TOP,SIZE)])[0]
                            m = batch["masks"].bool().cpu().numpy()
                            s = batch["scores"].float().cpu().numpy()
                            if len(m):
                                assert m.shape[1:]==(SIZE+TOP,SIZE)
                                keep = m[:,TOP:].any((1,2)) & ((m.sum(2) @ (np.arange(SIZE+TOP)-TOP))>=0)
                                s = s[keep]
                                m = m[keep,TOP:]
                            data[name+"_s"] = s
                            data[name+"_m"] = np.packbits(m.reshape(len(m),SIZE*SIZE),axis=1)
                            del result,batch
                        del vision
                    tmp = path.with_suffix(".tmp")
                    with tmp.open("wb") as f:
                        np.savez_compressed(f,**data)
                    tmp.replace(path)
                    if n==0:
                        print(group,r["id"],"started",flush=True)
                print(group,r["id"],"done, peak MiB",torch.cuda.max_memory_allocated()/2**20,flush=True)


if __name__=="__main__":
    import sys
    main("--strip" in sys.argv)
