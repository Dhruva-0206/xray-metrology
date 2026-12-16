"""V2 test by default, or explicitly --shift. Verify both locks first."""
import sys
import csv
import json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from src.bridge_v2 import ROOT, layout
from src.freeze import LOCK, digest, COLS, RUNS, SEEDS, ARMS
from src.calibration_lock import THRESHOLDS
from src.calibration_prepare import scene
from src.calibration_templates import prepare

SPLIT = "shift" if "--shift" in sys.argv else "test"
OUT = RUNS.parent/("shift_v1" if SPLIT=="shift" else "independent_v1")
SHA = "a6b461ab3a43d9658c22a9728932effb413e92d2e9420db44826f679420226d8"


def locked():
    if digest(THRESHOLDS) != SHA:
        raise ValueError("Decision lock changed")
    cuts = json.loads(THRESHOLDS.read_text())
    if digest(LOCK) != cuts["freeze_sha256"]:
        raise ValueError("Model lock changed")
    lock = json.loads(LOCK.read_text())
    assert lock["columns"]==COLS
    keys = sorted(k for s,_,k in layout() if s==SPLIT)
    assert set(keys).isdisjoint(k for s,_,k in layout() if s!=SPLIT)
    assert len(set(keys))==40 and set(keys).isdisjoint(lock["calibration_keys"])
    for seed in SEEDS:
        folder = RUNS/str(seed)
        run = json.loads((folder/"run.json").read_text())
        assert set(keys).isdisjoint(run["train"]+run["validation"])
        assert digest(folder/"image.pt")==lock["checkpoints"][str(seed)]
    return lock, cuts["thresholds"], keys


def main():
    _,_,keys = locked()
    with (ROOT/"manifest.csv").open() as f:
        hashes = {int(r["key"]):r["sha256"] for r in csv.DictReader(f) if r["split"]==SPLIT}
    assert sorted(hashes)==keys
    OUT.mkdir(exist_ok=False)
    (OUT/"lock.json").write_bytes(LOCK.read_bytes())
    (OUT/f"{SPLIT}_keys.json").write_text(json.dumps(keys))
    with ProcessPoolExecutor(4) as pool:
        data = list(pool.map(scene,[(key,hashes[key],SPLIT) for key in keys]))
    for j,name in enumerate(("all","withheld","fbp","centers")):
        a = np.array([d[j] for d in data])
        if j<2:
            a = a.astype("f").reshape(40,4,2,2,128,128)
        assert np.isfinite(a).all()
        np.save(OUT/f"{name}.npy",a)
        print(name,a.shape)


def libraries():
    locked()
    with ProcessPoolExecutor(4) as pool:
        for job in pool.map(prepare,[(s,a,OUT) for s in SEEDS for a in ARMS]):
            print(job[:2],flush=True)
    (OUT/"templates.ready").touch(exist_ok=False)


if __name__=="__main__":
    main()
