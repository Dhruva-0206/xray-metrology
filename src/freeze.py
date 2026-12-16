"""Lock development fits before independent threshold calibration."""
import hashlib
import json
import numpy as np
from scipy.special import expit
from src.cost_audit import ARMS, SEEDS, DEST, calibrate
from src.connection_scores import OUT as ROBUST, RUNS
from src.bridge_v2 import BASE, layout

LOCK = BASE/"docs/frozen_v1.json"
OUT = DEST.parent/"calibration_v1"
COLS = {"fixed":[0], "cnn":[0], "image":[2], "counts":[3], "fusion":[2,3]}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def predict(data, model):
    z = np.arcsinh(data / np.array(model["scale"]))
    return expit(np.column_stack((np.ones(len(z)),z)) @ model["weights"])


def fit(data, y, valid):
    scale = np.maximum(np.median(abs(data[valid]),axis=0),1e-6)
    z = np.arcsinh(data / scale)
    design = np.column_stack((np.ones(len(z)),z))
    weights = calibrate(design[valid],y[valid].astype(float),design,return_weights=True)
    model = dict(scale=scale.tolist(), weights=weights.tolist())
    np.testing.assert_allclose(predict(data,model),calibrate(design[valid],y[valid].astype(float),design))
    return model


def main():
    old = json.loads((DEST/"checkpoints.json").read_text())
    checks = {str(s):digest(RUNS/str(s)/"image.pt") for s in SEEDS}
    assert checks == old["checkpoints"]
    keys = sorted(key for split,_,key in layout() if split=="calibration")
    assert len(keys)==40 and not set(keys).intersection(old["keys"])
    record = dict(checkpoints=checks, calibration_keys=keys, models={}, inputs={},
                  columns=COLS, miss_percent=10, seeds=SEEDS, arms=ARMS)
    with np.load(ROBUST/"42.npz") as z:
        fbp = z["validation_fbp"]
    for arm in ARMS:
        path = DEST/f"{arm}_policies.npz"
        record["inputs"][arm] = digest(path)
        with np.load(path) as z:
            np.testing.assert_array_equal(z["seeds"],SEEDS)
            np.testing.assert_array_equal(z["meta"],fbp[:,:5])
            y = z["meta"][:,4].astype(bool)
            record["models"][arm] = {str(s):{name:fit(x[:,cols],y,x[:,1]>=.5)
                for name,cols in COLS.items()} for s,x in zip(SEEDS,z["x"])}
    record["fbp_fixed"] = fit(fbp[:,5:6],y,fbp[:,6]>=.5)
    with LOCK.open("x") as f:
        json.dump(record,f,indent=2,sort_keys=True)
        f.write("\n")


if __name__=="__main__":
    main()
