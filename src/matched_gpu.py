"""Score candidates against observed counts only. No target or class input."""
from pathlib import Path
import json
import numpy as np
import torch
from train_bridge import Counts, ROOT, FLUX, VIEWS
from failure_gpu import costs

BASE=Path("/outputs")
DEST=BASE/"verification_v2"


@torch.inference_mode()
def score(seed):
    keys=json.loads((BASE/"horizon_v1/42/run.json").read_text())["validation"]
    for arm in ("all","withheld"):
        ims=np.load((BASE/"bridge_models"/str(seed)/"validation_image.npy" if arm=="all" else DEST/f"{seed}_withheld.npy"),mmap_mode="r")
        candidates=np.load(DEST/f"{seed}_{arm}_candidates.npy",mmap_mode="r").reshape(40,4,4,12,128,128)
        result=np.empty((40,4,4,2,12))
        for j,v in enumerate(VIEWS):
            op=Counts(v)
            keep=np.arange(v)%3==1 if arm=="withheld" else np.ones(v,bool)
            op.grid=op.grid.reshape(v,128,128,2)[keep].reshape(1,-1,128,2)
            op.views=int(keep.sum())
            for i,key in enumerate(keys):
                with np.load(ROOT/"validation"/f"{key:04}.npz") as z:
                    wide=int(z["blur"]>.5)
                    obs=np.concatenate([z[f"counts_{v}_{f}"].transpose(0,2,1)[:,keep] for f in FLUX])
                raw=torch.tensor(obs.astype(float),device="cuda")[:,None]
                original=ims[i,j].reshape(4,1,128,128)
                data=np.concatenate([original,candidates[i,j]],axis=1)
                x=torch.tensor(data,device="cuda").reshape(52,1,128,128)
                flux=torch.tensor(np.repeat(FLUX,26),device="cuda")
                mu=op(x,torch.full((52,),wide,device="cuda"),flux).reshape(4,13,-1,128)
                result[i,j,:,0]=costs(mu,raw).cpu().numpy()
                result[i,j,:,1]=np.square(data[:,1:]-original).sum((-1,-2))
            print(seed,arm,v,flush=True)
        assert np.isfinite(result).all()
        np.save(DEST/f"{seed}_{arm}_costs.npy",result.reshape(640,2,12))


if __name__=="__main__":
    for seed in range(42,47):
        score(seed)
