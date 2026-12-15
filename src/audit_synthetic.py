"""Check all files and summarize validation only."""
from src.synthetic import ROOT, SCANS, SPLITS, THETA, geometry, gap
from collections import defaultdict
import csv, hashlib
import numpy as np

def audit():
    groups = defaultdict(list)
    with (ROOT / "manifest.csv").open() as f:
        for r in csv.DictReader(f):
            groups[int(r["id"])].append(r)
    seen = set()
    start = 0
    for split, n in SPLITS.items():
        assert len(list((ROOT/split).glob("*.npz"))) == n
        for i in range(start, start+n):
            rows = groups[i]
            assert len(rows) == len(SCANS)
            with np.load(ROOT/split/f"{i:04}.npz") as a:
                assert a["geometry_id"] == i
                clean = a["clean"]
                assert np.array_equal(clean, geometry(i)["clean"])
                seen.add(hashlib.sha256(clean.tobytes()).digest())
                assert gap(a["masks"].any(0)) == (int(a["raster_px"]), "ok")
                assert np.array_equal(a["theta"], THETA)
                assert np.array_equal(a["settings"], SCANS)
                for j, r in enumerate(rows):
                    assert r["split"] == split and int(r["scan"]) == j
                    assert tuple(float(r[k]) for k in ("views","blur","noise")) == SCANS[j]
                    assert float(r["continuous_px"]) == a["continuous_px"]
                    assert int(r["raster_px"]) == a["raster_px"]
                    for key, shape in [(f"projection_{j}", (128, SCANS[j][0])),
                                       (f"fbp_{j}", (128,128))]:
                        x = a[key]
                        assert x.shape == shape and np.isfinite(x).all()
        start += n
    assert len(seen) == len(groups) == start
    print(start, "unique geometries verified")
    val = [r for rows in groups.values() for r in rows if r["split"] == "validation"]
    for key in ("fbp","gaussian"):
        valid = [r for r in val if r[key+"_status"] == "ok"]
        estimates = np.array([float(r[key+"_px"]) for r in valid])
        for ref in ("raster_px", "continuous_px"):
            truth = np.array([float(r[ref]) for r in valid])
            print(key, ref, len(valid), "/", len(val), "MAE", abs(estimates-truth).mean(),
                  "bias", (estimates-truth).mean())

if __name__ == "__main__":
    audit()

