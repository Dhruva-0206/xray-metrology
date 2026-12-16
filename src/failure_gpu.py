"""Validation-only one-factor perturbations. No retraining or decision changes."""
import json
from pathlib import Path
import numpy as np
import torch
if __package__:
    from .train_bridge import Counts, VIEWS, FLUX, ROOT
    from .local_edits import alternatives
else:
    from train_bridge import Counts, VIEWS, FLUX, ROOT
    from local_edits import alternatives

BASE=Path("/outputs")
DEST=BASE/"failure_v1"
SCENARIOS=("replay","blur_swapped","detector_minus","detector_plus","oracle_background")


def shift(a,direction):
    """Half-bin displacement, replicating the end bin."""
    if direction not in (-1,1):
        raise ValueError(direction)
    b=torch.roll(a,direction,-1)
    end=0 if direction==1 else -1
    b[...,end]=a[...,end]
    return (a+b)/2


def costs(mu,raw):
    mu=mu.double()
    ref=mu[:,:1]
    return (mu[:,1:]-ref-raw*torch.log(mu[:,1:]/ref)).sum((-1,-2))


@torch.inference_mode()
def main():
    keys=json.loads((BASE/"horizon_v1/42/run.json").read_text())["validation"]
    assert len(keys)==40
    for arm in ("all","withheld"):
        images=np.load(BASE/"verify_v1"/(arm+"_images.npy"))
        result={s:np.empty((40,4,2,2,6)) for s in SCENARIOS}
        for j,v in enumerate(VIEWS):
            op=Counts(v)
            use=np.arange(v)%3==1 if arm=="withheld" else np.ones(v,bool)
            op.grid=op.grid.reshape(v,128,128,2)[use].reshape(1,-1,128,2)
            op.views=int(use.sum())
            for i,key in enumerate(keys):
                with np.load(ROOT/"validation"/f"{key:04}.npz") as z:
                    seeds=z["centers_yx"]
                    wide=int(z["blur"]>.5)
                    obs=np.concatenate([z[f"counts_{v}_{f}"].transpose(0,2,1)[:,use] for f in FLUX])
                    clean=np.tile(z["clean"],(2,1,1))
                raw=torch.tensor(obs.astype(float),device="cuda")[:,None]
                a=images[i,j].reshape(4,128,128)
                edits=np.stack([alternatives(x,seeds) for x in a])
                flux=torch.tensor(np.repeat(FLUX,14),device="cuda")
                def forward(data,blur):
                    x=torch.tensor(data,device="cuda").reshape(28,1,128,128)
                    return op(x,torch.full((28,),blur,device="cuda"),flux).reshape(4,7,-1,128)
                def save(name,mu):
                    result[name][i,j]=costs(mu,raw).cpu().numpy().reshape(2,2,6)
                mu=forward(edits,wide)
                save("replay",mu)
                save("blur_swapped",forward(edits,1-wide))
                save("detector_minus",shift(mu,-1))
                save("detector_plus",shift(mu,1))
                # Diagnostic only. Preserve every edit delta, replace only distant background.
                y,x=np.indices((128,128))-seeds.mean(0)[:,None,None]
                far=x*x+y*y>24**2
                assert np.all(clean[0,far]==clean[1,far])
                oracle=edits.copy()
                oracle[:,:,far]=clean[:,None,far]
                assert np.array_equal(oracle[:,:,~far],edits[:,:,~far])
                save("oracle_background",forward(oracle,wide))
            print(arm,v,flush=True)
        old=np.load(BASE/"verify_v1"/(arm+"_scores.npy"))[...,3:9]
        print("Max replay discrepancy",np.max(abs(old-result["replay"])),flush=True)
        np.testing.assert_allclose(result["replay"],old,atol=.01,rtol=.001)
        np.savez(DEST/(arm+".npz"),**result)


if __name__=="__main__":
    main()
