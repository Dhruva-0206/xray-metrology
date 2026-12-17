"""15-view inference with a local verified interrupted-neck model bundle."""
import numpy as np

from src.material_bank import ANGLES, SCALE, VISIBLE, backproject, network
from src.neck_bank import features, simulate
from src.neck_score import OUT, SETS, load_models


def detector(expected):
    import torch
    models,lock = load_models(expected)
    net = network()
    cutoff = lock["thresholds"]["combined"]

    def inspect(read,flux,blur):
        raw = np.column_stack([np.asarray(read(int(j))).copy() for j in VISIBLE])
        if raw.shape!=(128,15) or not np.isfinite(raw).all() or raw.min()<0 or flux<=0:
            raise ValueError("Invalid 15-view count bank")
        sino = -np.log(np.maximum(raw,1)/flux)/SCALE
        x = backproject(sino.astype("f"),ANGLES)
        with torch.inference_mode():
            image = net(torch.from_numpy(x.astype("f")[None,None])).numpy()[0,0]
        row = features(image,raw,flux,blur)
        score = float(models["combined"].predict_proba([row])[0,1])
        return score,score>=cutoff

    return inspect


def audit(expected):
    inspect = detector(expected)
    for d,group in enumerate(("nominal","shift")):
        n = SETS[group][1]
        with np.load(OUT/"scores.npz") as z:
            saved = z["combined"][d]
        for i in (0,n//2,n-1):
            _,counts,blur = simulate((group,i))
            for k,raw in enumerate(counts):
                seen = []

                def read(j):
                    seen.append(j)
                    return raw[:,list(VISIBLE).index(j)]

                score,_ = inspect(read,(2000,20000)[k//5],blur)
                np.testing.assert_array_equal(seen,VISIBLE)
                np.testing.assert_allclose(score,saved[i,k//5,k%5],rtol=0,atol=1e-10)
        print(group,"30 traces passed")


if __name__=="__main__":
    import sys
    audit(sys.argv[1])
