"""New V3 development cohort. No previous banks or holdout scenes."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from src.bridge_v2 import BASE, geometry, backproject, THETA, SCALE
from src.one_view import VISIBLE

OUT = BASE/"outputs/interpret_v1"
N = 480
FIRST = 20000
NOISE = 31706


def split(n):
    if not 0 <= n < N:
        raise ValueError("Outside development bank")
    return "fit" if n < 240 else "calibration" if n < 320 else "evaluation"


def simulate(n):
    g = geometry("development",n,FIRST+n)
    blur = float(g["blur"])
    from scipy.ndimage import gaussian_filter1d
    from src.bridge_v2 import radon
    angles = THETA[VISIBLE]
    transmission = np.stack([gaussian_filter1d(np.exp(-SCALE*radon(a,angles)),blur,axis=0)
                             for a in g["clean"]])
    scans,obs = [],[]
    for flux in (2000,20000):
        for slot in (0,1):
            rng = np.random.default_rng([NOISE,n,flux,slot])
            raw = rng.poisson(flux*transmission[slot]).astype("int32")
            scans.append(backproject((-np.log(np.maximum(raw,1)/flux)/SCALE).astype("f"),angles))
            obs.append(raw)
    return np.stack(scans).astype("f"),np.stack(obs),blur,g["bridge"]


def main():
    import torch
    from src.train import ResidualCNN
    from src.freeze import LOCK, RUNS, SEEDS, digest
    lock = json.loads(LOCK.read_text())
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    nets = []
    for seed in SEEDS:
        path = RUNS/str(seed)/"image.pt"
        assert digest(path)==lock["checkpoints"][str(seed)]
        net = ResidualCNN().eval()
        net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["weights"])
        nets.append(net)
    manifest = []
    with ProcessPoolExecutor(4) as pool, torch.inference_mode():
        for start in range(0,N,8):
            cases = list(pool.map(simulate,range(start,start+8)))
            x = torch.from_numpy(np.concatenate([r[0] for r in cases])[:,None])
            pred = np.stack([net(x)[:,0].numpy() for net in nets],axis=1).reshape(8,4,5,128,128)
            assert np.isfinite(pred).all()
            for j,(_,raw,blur,y) in enumerate(cases):
                n = start+j
                path = OUT/f"{FIRST+n}.npz"
                np.savez(path,images=pred[j],counts=raw,blur=blur)
                manifest.append(dict(key=FIRST+n,split=split(n),sha256=digest(path),labels=y.tolist()))
            if (start+8)%40==0:
                print(start+8,flush=True)
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2))


if __name__=="__main__":
    main()
