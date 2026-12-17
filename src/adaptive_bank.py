"""Fresh synthetic development bank shared by sequential policies."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src.one_view import BASE, THETA, VISIBLE, SCALE, backproject, geometry, means

OUT = BASE/"outputs/adaptive_v1"
FIRST = 30000
N = 320


def simulate(n):
    g = geometry("development",n,FIRST+n)
    blur = float(g["blur"])
    transmission = [means(a,blur,1.) for a in g["clean"]]
    scans,counts = [],[]
    for flux in (2000,20000):
        for slot in range(2):
            rng = np.random.default_rng([41801,n,flux,slot])
            bank = rng.poisson(flux*transmission[slot]).astype("int32")
            scans.append(backproject((-np.log(np.maximum(bank[:,VISIBLE],1)/flux)/SCALE).astype("f"),
                                     THETA[VISIBLE]))
            counts.append(bank)
    return np.stack(scans).astype("f"),np.stack(counts),blur,g["bridge"]


def main():
    import torch
    from src.train import ResidualCNN
    from src.freeze import LOCK, RUNS, digest
    path = RUNS/"42"/"image.pt"
    if digest(path)!=json.loads(LOCK.read_text())["checkpoints"]["42"]:
        raise ValueError("Unexpected CNN checkpoint")
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(3)
    net = ResidualCNN().eval()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["weights"])
    manifest = []
    with ProcessPoolExecutor(4) as pool, torch.inference_mode():
        for n,(x,counts,blur,labels) in enumerate(pool.map(simulate,range(N))):
            images = net(torch.from_numpy(x[:,None])).numpy()[:,0]
            f = OUT/f"{FIRST+n}.npz"
            np.savez(f,images=images,counts=counts,blur=blur)
            manifest.append(dict(key=FIRST+n,labels=labels.tolist(),sha256=digest(f)))
            if n%40==39:
                print(n+1,flush=True)
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2))


if __name__=="__main__":
    main()
