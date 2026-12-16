"""Use the same fitted templates and connectivity extractor as validation."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from src.freeze import OUT, SEEDS, ARMS, LOCK
from src.fit_surfaces import templates
from src.connection_scores import strength


def prepare(job):
    seed,arm,*extra = job
    dest = extra[0] if extra else OUT
    a = np.load(dest/f"{seed}_{arm}.npy",mmap_mode="r").reshape(-1,128,128)
    centers = np.load(dest/"centers.npy")
    path = dest/f"{seed}_{arm}_templates.npy"
    if path.exists():
        raise FileExistsError(path)
    lib = np.lib.format.open_memmap(path,"w+",dtype="f",shape=(640,12,128,128))
    scores = []
    for n, image in enumerate(a):
        lib[n], pars = templates(image)
        scores.append([*strength(image,centers[n//16]),pars[-1]])
    lib.flush()
    np.save(dest/f"{seed}_{arm}_strength.npy",np.array(scores))
    return job


if __name__=="__main__":
    assert LOCK.read_bytes()==(OUT/"lock.json").read_bytes()
    with ProcessPoolExecutor(4) as pool:
        for job in pool.map(prepare,[(s,a) for s in SEEDS for a in ARMS]):
            print(job,flush=True)
    (OUT/"templates.ready").touch(exist_ok=False)
