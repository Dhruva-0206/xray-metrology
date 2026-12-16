"""Run twice via gpu.ps1, with calibration_templates between invocations."""
import hashlib
import json
import numpy as np
import torch
from train_bridge import OUT as RUNS, ROOT, ResidualCNN, Counts, VIEWS, FLUX
from failure_gpu import costs

OUT = RUNS.parent/"calibration_v1"


@torch.inference_mode()
def main(split="calibration"):
    assert split in ("calibration","test","shift")
    OUT = RUNS.parent/{"test":"independent_v1","shift":"shift_v1","calibration":"calibration_v1"}[split]
    lock = json.loads((OUT/"lock.json").read_text())
    keys = lock["calibration_keys"] if split=="calibration" else json.loads((OUT/f"{split}_keys.json").read_text())
    scoring = (OUT/"templates.ready").exists()
    print(torch.__version__,torch.cuda.get_device_name(),scoring,flush=True)
    for seed in lock["seeds"]:
        checkpoint = RUNS/str(seed)/"image.pt"
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==lock["checkpoints"][str(seed)]
        net = ResidualCNN().cuda().eval()
        net.load_state_dict(torch.load(checkpoint,weights_only=True)["weights"])
        for arm in lock["arms"]:
            prefix = OUT/f"{seed}_{arm}"
            if not scoring:
                a = np.load(OUT/f"{arm}.npy")
                batches = torch.from_numpy(a.reshape(-1,1,128,128)).cuda().split(32)
                result = torch.cat([net(b) for b in batches]).cpu().numpy().reshape(a.shape)
                target = prefix.with_suffix(".npy")
            else:
                ims = np.load(prefix.with_suffix(".npy"),mmap_mode="r")
                candidates = np.load(str(prefix)+"_templates.npy",mmap_mode="r").reshape(40,4,4,12,128,128)
                result = np.empty((40,4,4,2,12))
                for j,v in enumerate(VIEWS):
                    op = Counts(v)
                    keep = np.arange(v)%3==1 if arm=="withheld" else np.ones(v,bool)
                    op.grid = op.grid.reshape(v,128,128,2)[keep].reshape(1,-1,128,2)
                    op.views = int(keep.sum())
                    for i,key in enumerate(keys):
                        with np.load(ROOT/split/f"{key:04}.npz") as z:
                            wide = int(z["blur"]>.5)
                            obs = np.concatenate([z[f"counts_{v}_{f}"].transpose(0,2,1)[:,keep] for f in FLUX])
                        raw = torch.tensor(obs.astype(float),device="cuda")[:,None]
                        original = ims[i,j].reshape(4,1,128,128)
                        data = np.concatenate([original,candidates[i,j]],axis=1)
                        x = torch.tensor(data,device="cuda").reshape(52,1,128,128)
                        flux = torch.tensor(np.repeat(FLUX,26),device="cuda")
                        mu = op(x,torch.full((52,),wide,device="cuda"),flux).reshape(4,13,-1,128)
                        result[i,j,:,0] = costs(mu,raw).cpu().numpy()
                        result[i,j,:,1] = np.square(data[:,1:]-original).sum((-1,-2))
                target = OUT/f"{seed}_{arm}_costs.npy"
            assert np.isfinite(result).all()
            with target.open("xb") as f:
                np.save(f,result)
            print(target,flush=True)


if __name__=="__main__":
    main()
