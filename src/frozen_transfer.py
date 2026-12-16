"""Frozen V1 transfer. No optimizer. Images only, train and validation scenes."""
import hashlib
import json
import datetime as dt
from pathlib import Path
import numpy as np
import torch
from train import ResidualCNN

OUT = Path("/outputs/detectability_v1")
DATA = Path("/data/synthetic_v2")
NAMES = ["image","boundary","projection","combined"]


@torch.inference_mode()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    info = dict(start=dt.datetime.now(dt.timezone.utc).isoformat(), device=device,
                torch=torch.__version__, names=NAMES, weights={}, scenes={})
    models = []
    for name in NAMES:
        path = OUT.parent/(name+"_v1")/"best.pt"
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = ResidualCNN()
        model.load_state_dict(ckpt["weights"])
        models.append(model.eval().to(device))
        info["weights"][name] = [ckpt["epoch"], hashlib.sha256(path.read_bytes()).hexdigest()]
    for split, count in [("validation",40), ("train",200)]:
        folder = OUT/split
        folder.mkdir(exist_ok=True)
        files = sorted((DATA/split).glob("*.npz"))
        assert len(files)==count
        for path in files:
            with np.load(path) as z:
                imgs = np.stack([z[f"fbp_{v}_{f}"] for v in z["views"] for f in z["flux"]])
            batch = torch.from_numpy(imgs.reshape(-1,1,128,128)).to(device)
            y = torch.stack([m(batch) for m in models]).cpu().numpy().reshape(4,8,2,128,128)
            assert np.isfinite(y).all()
            np.save(folder/(path.stem+".npy"),y)
        print(split,count,flush=True)
        info["scenes"][split]=count
    info["end"]=dt.datetime.now(dt.timezone.utc).isoformat()
    (OUT/"inference.json").write_text(json.dumps(info,indent=2))


if __name__=="__main__":
    main()
