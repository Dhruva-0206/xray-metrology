"""Prepare only locked calibration scenes. No class labels are loaded here."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from src.freeze import OUT, LOCK, digest
from src.bridge_v2 import ROOT, VIEWS, FLUX, layout
from src.withheld import reduced
from src.connection_scores import strength


def scene(job):
    key, expected, *extra = job
    split = extra[0] if extra else "calibration"
    assert split in ("calibration","test","shift")
    path = ROOT/split/f"{key:04}.npz"
    if digest(path)!=expected:
        raise ValueError("Scene hash mismatch")
    full, partial, controls = [], [], []
    with np.load(path) as z:
        centers = z["centers_yx"]
        for v in VIEWS:
            for f in FLUX:
                for a, raw in zip(z[f"fbp_{v}_{f}"],z[f"counts_{v}_{f}"]):
                    full.append(a)
                    partial.append(reduced(raw,f))
                    controls.append(strength(a,centers))
    return full,partial,controls,centers


def main():
    lock = json.loads(LOCK.read_text())
    keys = lock["calibration_keys"]
    assert keys == sorted(k for s,_,k in layout() if s=="calibration")
    with (ROOT/"manifest.csv").open() as f:
        hashes = {int(r["key"]):r["sha256"] for r in csv.DictReader(f) if r["split"]=="calibration"}
    assert sorted(hashes)==keys
    OUT.mkdir(exist_ok=False)
    (OUT/"lock.json").write_bytes(LOCK.read_bytes())
    with ProcessPoolExecutor(4) as pool:
        data = list(pool.map(scene,[(key,hashes[key]) for key in keys]))
    for j,name in enumerate(("all","withheld","fbp","centers")):
        a = np.array([d[j] for d in data])
        if j < 2:
            a = a.astype("f").reshape(40,4,2,2,128,128)
        assert np.isfinite(a).all()
        np.save(OUT/f"{name}.npy",a)
        print(name,a.shape)


if __name__=="__main__":
    main()
