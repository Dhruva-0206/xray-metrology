"""Reconstruct validation only, excluding one in three angles."""
import json
import numpy as np
from src.bridge_v2 import BASE,ROOT,THETA,SCALE,VIEWS,FLUX,backproject

OUT=BASE/"outputs/verify_v1"


def retained(raw):
    return np.arange(raw.shape[-1])%3!=1


def reduced(raw,flux):
    keep=retained(raw)
    angles=THETA[::120//raw.shape[-1]][keep]
    p=-np.log(np.maximum(raw[:,keep].astype(float),1)/flux)/SCALE
    return backproject(p.astype("f"),angles)


def main():
    keys=json.loads((BASE/"outputs/horizon_v1/42/run.json").read_text())["validation"]
    data=np.empty((40,4,2,2,128,128),np.float32)
    for i,key in enumerate(keys):
        with np.load(ROOT/"validation"/f"{key:04}.npz") as z:
            for j,v in enumerate(VIEWS):
                for k,f in enumerate(FLUX):
                    for slot,raw in enumerate(z[f"counts_{v}_{f}"]):
                        data[i,j,k,slot]=reduced(raw,f)
    assert np.isfinite(data).all()
    with (OUT/"reduced_fbp.npy").open("xb") as f:
        np.save(f,data)
    print(data.shape)


if __name__=="__main__":
    main()
