"""Offline paired V2 training. Launch with gpu.ps1 train_bridge.py."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
if __package__:
    from .train import ResidualCNN
else:
    from train import ResidualCNN

ROOT=Path("/data/synthetic_v2")
OUT=Path("/outputs/bridge_models")
VIEWS=(15,30,60,120)
FLUX=(2000,20000)
MODELS=("image","boundary","projection","combined")
DEVICE="cuda"


def kernel(sigma):
    r=int(4*sigma+.5)
    weights=np.exp(-.5*(np.arange(-r,r+1)/sigma)**2)
    padded=np.pad(np.eye(128),((r,r),(0,0)),mode="symmetric")
    return sum(w*padded[i:i+128] for i,w in enumerate(weights/weights.sum()))


class Counts:
    def __init__(self, views,device=DEVICE,dtype=torch.float32):
        self.views=views
        a=np.arange(views)[:,None,None]*(np.pi/views)
        y,x=np.indices((128,128))-63.5
        c,s=np.cos(a),np.sin(a)
        xy=np.stack([c*x-s*y,s*x+c*y],axis=-1)/63.5
        xy[abs(xy)>1+1e-10]=3
        self.grid=torch.as_tensor(xy.reshape(1,-1,128,2),device=device,dtype=dtype)
        self.blur=torch.as_tensor(np.stack([kernel(.35),kernel(.95)]),device=device,dtype=dtype)

    def __call__(self,x,wide,flux):
        rays=F.grid_sample(x.transpose(0,1),self.grid,align_corners=True)
        lines=rays.reshape(len(x),self.views,128,128).sum(2)
        transmission=torch.exp(-.04*lines)
        return torch.bmm(transmission,self.blur[wide].transpose(1,2))*flux[:,None,None]


def band(y,centers):
    # Restrict morphological edge loss to facing surfaces and neck.
    u,v=torch.meshgrid(torch.arange(128,device=y.device),torch.arange(128,device=y.device),indexing="ij")
    mid=centers.to(y.dtype).mean(1)
    roi=(u-mid[:,0,None,None])**2+(v-mid[:,1,None,None])**2<=10**2
    binary=(y>=.5).float()
    edges=F.max_pool2d(binary,3,1,1)+F.max_pool2d(-binary,3,1,1)
    return edges*roi[:,None]


def load_data(split):
    assert split in ("train","validation")
    files=sorted((ROOT/split).glob("*.npz"))
    assert len(files)==(200 if split=="train" else 40)
    targets=[]; centers=[]; wide=[]
    inputs={v:[] for v in VIEWS}
    counts={v:[] for v in VIEWS}
    for path in files:
        with np.load(path) as z:
            assert tuple(z["views"])==VIEWS and tuple(z["flux"])==FLUX
            assert float(z["scale"])==.04 and float(z["blur"]) in (.35,.95)
            targets.extend(z["clean"])
            centers.extend([z["centers_yx"]]*2)
            wide.extend([int(z["blur"]>.5)]*2)
            for v in VIEWS:
                for f in FLUX:
                    inputs[v].extend(z[f"fbp_{v}_{f}"])
                    counts[v].extend(z[f"counts_{v}_{f}"].transpose(0,2,1))
    tensor=lambda a:torch.as_tensor(np.array(a),device=DEVICE,dtype=torch.float32)
    y=tensor(targets)[:,None]
    masks=band(y,tensor(centers))
    assert (masks.sum((1,2,3))>0).all()
    ids=torch.arange(len(y),device=DEVICE).reshape(-1,2).repeat(1,2).flatten()
    exposure=tensor([2000,2000,20000,20000]*len(files))
    return dict(keys=[int(p.stem) for p in files],target=y[ids],mask=masks[ids],
                wide=tensor(wide).long()[ids],flux=exposure,
                x={v:tensor(inputs[v])[:,None] for v in VIEWS},
                raw={v:tensor(counts[v]) for v in VIEWS})


def verify(d,ops):
    for v in VIEWS:
        target=d["target"][:40].clone().requires_grad_()
        pred=ops[v](target,d["wide"][:40],d["flux"][:40])
        actual=d["raw"][v][:40]
        residual=((pred-actual)/pred.sqrt()).abs().mean()
        assert .73<residual.item()<.87
        residual.backward()
        assert torch.isfinite(target.grad).all() and target.grad.abs().sum()>0
        print("Checked",v,residual.item(),flush=True)


def fit(seed,name,d,val,ops,folder,epochs=8,patience=None):
    torch.manual_seed(seed)
    net=ResidualCNN().to(DEVICE)
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    rng=np.random.default_rng(seed)
    best=float("inf")
    path=folder/(name+".pt")
    stale=0
    for epoch in range(1,epochs+1):
        batches=[(v,idx) for v in VIEWS for idx in np.split(rng.permutation(len(d["target"])),25)]
        rng.shuffle(batches)
        net.train()
        total=torch.zeros((),device=DEVICE)
        for v,indices in batches:
            idx=torch.as_tensor(indices,device=DEVICE)
            opt.zero_grad(set_to_none=True)
            pred=net(d["x"][v][idx])
            err=(pred-d["target"][idx]).abs()
            loss=err.mean()
            if name in ("boundary","combined"):
                w=d["mask"][idx]
                loss=loss+.1*(err*w).sum()/w.sum()
            if name in ("projection","combined"):
                expected=ops[v](pred,d["wide"][idx],d["flux"][idx])
                raw=d["raw"][v][idx]
                loss=loss+.002*((expected-raw).abs()/expected.detach().clamp_min(1).sqrt()).mean()
            loss.backward()
            opt.step()
            total+=loss.detach()
        net.eval()
        with torch.no_grad():
            score=torch.stack([(net(val["x"][v])-val["target"]).abs().mean() for v in VIEWS]).mean().item()
        assert np.isfinite(score)
        with (folder/"history.csv").open("a") as log:
            print(name,epoch,total.item()/len(batches),score,sep=",",file=log)
        print(seed,name,epoch,round(score,6),flush=True)
        if score<best:
            stale=0
            best=score
            torch.save(dict(weights=net.state_dict(),epoch=epoch,score=best),path)
        else:
            stale+=1
        if patience and epoch==8:
            torch.save(torch.load(path,weights_only=True),folder/(name+"_early.pt"))
        if patience and epoch>=12 and stale>=patience:
            break
    checkpoint=torch.load(path,weights_only=True)
    net.load_state_dict(checkpoint["weights"])
    with torch.no_grad():
        for split,data in [("validation",val),("train",d)]:
            chunks=[]
            for v in VIEWS:
                result=torch.cat([net(b) for b in data["x"][v].split(32)])
                chunks.append(result.reshape(-1,2,2,128,128).cpu().numpy())
            images=np.stack(chunks,axis=1)
            assert np.isfinite(images).all()
            if split=="validation":
                assert abs(np.mean(abs(images-data["target"].reshape(-1,1,2,2,128,128).cpu().numpy()))-checkpoint["score"])<1e-6
            np.save(folder/f"{split}_{name}.npy",images)


    if patience:
        export_early(net,folder,name,val)


def export_early(net,folder,name,val):
    checkpoint=torch.load(folder/(name+"_early.pt"),weights_only=True)
    net.load_state_dict(checkpoint["weights"])
    with torch.no_grad():
        y=torch.stack([net(val["x"][v]) for v in VIEWS])
        assert abs((y-val["target"]).abs().mean().item()-checkpoint["score"])<1e-6
        images=y.reshape(4,-1,2,2,128,128).transpose(0,1)
        np.save(folder/f"validation_{name}_early.npy",images.cpu().numpy())


def main(seeds=(42,),out=OUT,epochs=8,patience=None):
    torch.backends.cudnn.deterministic=True
    out.mkdir(exist_ok=True)
    d=load_data("train")
    val=load_data("validation")
    assert not set(d["keys"])&set(val["keys"])
    ops={v:Counts(v) for v in VIEWS}
    verify(d,ops)
    for seed in seeds:
        folder=out/str(seed)
        folder.mkdir()
        (folder/"history.csv").write_text("model,epoch,objective,validation_l1\n")
        meta=dict(epochs=epochs,patience=patience,seed=seed,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
                  train=d["keys"],validation=val["keys"],start=time.time(),
                  code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        (folder/"run.json").write_text(json.dumps(meta))
        for name in MODELS:
            fit(seed,name,d,val,ops,folder,epochs,patience)
        meta["end"]=time.time()
        (folder/"run.json").write_text(json.dumps(meta))


if __name__=="__main__":
    main()
