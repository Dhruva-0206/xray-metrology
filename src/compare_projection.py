"""Evaluate matched projection residuals using the independent SciPy simulator."""
from src.pilot import radon
from src.compare_edges import read_run
from src.decisions import BASE
from scipy.ndimage import gaussian_filter1d
import numpy as np
import json


def main():
    runs = [read_run(s+"_v1") for s in ("image","boundary","projection")]
    ids = runs[0][0]
    for other, _, _ in runs[1:]:
        np.testing.assert_array_equal(ids, other)
    scores = []
    for k, (i,j) in enumerate(ids):
        with np.load(BASE/"data/synthetic_v1/validation"/f"{i:04}.npz") as z:
            views, blur, noise = z["settings"][j]
            angles = z["theta"][::60//int(views)]
            p = z[f"projection_{j}"]
        row = []
        for _,images,_ in runs:
            q = radon(images[k],angles)
            if blur:
                q = gaussian_filter1d(q,blur,axis=0)
            row.append(float(np.mean(np.abs(q-p))/noise))
        scores.append(row)
    result = dict(zip(("image","boundary","projection"), np.mean(scores,axis=0).tolist()))
    print(result)
    (BASE/"outputs/projection_v1/residuals.json").write_text(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
