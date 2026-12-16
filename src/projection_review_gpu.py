"""GPU projection evidence. Only acquisition metadata, counts and images."""
from pathlib import Path
import json
import hashlib
import numpy as np
import torch
from train_bridge import Counts, ResidualCNN, VIEWS, FLUX, ROOT
from local_edits import alternatives, evidence

OUT=Path("/outputs/verify_v1")
CNN=Path("/outputs/horizon_v1/42")


@torch.inference_mode()
def main():
    keys=json.loads((CNN/"run.json").read_text())["validation"]
    assert len(keys)==40
    net=ResidualCNN().cuda()
    net.load_state_dict(torch.load(CNN/"image.pt",weights_only=True)["weights"])
    net.eval()
    saved=np.load(CNN/"validation_image.npy",mmap_mode="r")
    reserved=np.load(OUT/"reduced_fbp.npy",mmap_mode="r")
    stats=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,
               sha256=hashlib.sha256((CNN/"image.pt").read_bytes()).hexdigest())
    for arm in ("all","withheld"):
        source=saved if arm=="all" else reserved
        result=np.zeros((40,4,2,2,15),float)
        images=np.empty_like(np.asarray(source),subok=False)
        for j,v in enumerate(VIEWS):
            op=Counts(v)
            use=np.arange(v)%3==1 if arm=="withheld" else np.ones(v,bool)
            op.grid=op.grid.reshape(v,128,128,2)[use].reshape(1,-1,128,2)
            op.views=int(use.sum())
            for i,key in enumerate(keys):
                with np.load(ROOT/"validation"/f"{key:04}.npz") as z:
                    seeds=z["centers_yx"]
                    wide=int(z["blur"]>.5)
                    raw=np.concatenate([z[f"counts_{v}_{f}"].transpose(0,2,1)[:,use] for f in FLUX])
                a=source[i,j].reshape(4,128,128)
                if arm=="withheld":
                    a=net(torch.tensor(a,device="cuda")[:,None])[:,0].cpu().numpy()
                images[i,j]=a.reshape(2,2,128,128)
                hypotheses=np.stack([alternatives(x,seeds) for x in a])
                x=torch.tensor(hypotheses,device="cuda").reshape(28,1,128,128)
                flux=torch.tensor(np.repeat(FLUX,14),device="cuda")
                mu=op(x,torch.full((28,),wide,device="cuda"),flux).reshape(4,7,-1).double()
                observed=torch.tensor(raw.astype(float),device="cuda").reshape(4,1,-1)
                base=mu[:,:1]
                # Poisson negative log likelihood relative to unchanged image.
                # Rays outside the edits cancel. Keep double precision for differences.
                delta=(mu[:,1:]-base-observed*torch.log(mu[:,1:]/base)).sum(-1)
                costs=delta.cpu().numpy()
                photo=((hypotheses[:,1:]-hypotheses[:,:1])**2).sum((2,3))
                global_error=((base-observed).abs()/base.sqrt()).mean(-1).cpu().numpy()
                values=np.column_stack([global_error,evidence(costs),evidence(photo),costs,photo])
                assert np.isfinite(values).all()
                result[i,j]=values.reshape(2,2,15)
            print(arm,v,flush=True)
        np.save(OUT/(arm+"_images.npy"),images)
        np.save(OUT/(arm+"_scores.npy"),result)
    (OUT/"gpu.json").write_text(json.dumps(stats,indent=2))


if __name__=="__main__":
    main()
