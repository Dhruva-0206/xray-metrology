"""Fit identical candidate libraries for image and count comparisons."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from src.fit_surfaces import templates
from src.connection_scores import strength, ROOT, BASE

DEST=BASE/"outputs/verification_v2"
SEEDS=tuple(range(42,47))
ARMS=("all","withheld")


def source(seed,arm):
    if arm=="all":
        return BASE/f"outputs/bridge_models/{seed}/validation_image.npy"
    return DEST/f"{seed}_withheld.npy"


def prepare(job):
    seed,arm=job
    keys=json.loads((DEST/"checkpoints.json").read_text())["keys"]
    images=np.load(source(seed,arm),mmap_mode="r").reshape(-1,128,128)
    fits=np.lib.format.open_memmap(DEST/f"{seed}_{arm}_candidates.npy","w+",
                                  dtype="f",shape=(640,12,128,128))
    scores=[]
    for i,key in enumerate(keys):
        with np.load(ROOT/"validation"/f"{key:04}.npz") as z:
            centers=z["centers_yx"]
        for n in range(16*i,16*i+16):
            fits[n],pars=templates(images[n])
            scores.append([*strength(images[n],centers),pars[-1]])
    fits.flush()
    np.save(DEST/f"{seed}_{arm}_scores.npy",np.array(scores))
    return seed,arm,sum(x[-1] for x in scores)


if __name__=="__main__":
    with ProcessPoolExecutor(4) as pool:
        for result in pool.map(prepare,[(s,a) for s in SEEDS for a in ARMS]):
            print(result,flush=True)
