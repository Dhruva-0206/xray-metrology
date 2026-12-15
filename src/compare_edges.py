"""Paired validation comparison. Run after scoring both models."""
import csv
import numpy as np
from src.boundary import facing_band
from src.decisions import BASE, decision


def read_run(name):
    folder = BASE/"outputs"/name
    with np.load(folder/"validation.npz") as z:
        ids, images = z["ids"], z["images"]
    with (folder/"decisions.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["method"] == "cnn"]
    assert np.array_equal(ids, [(int(r["geometry"]), int(r["scan"])) for r in rows])
    return ids, images, rows


def main():
    ids, first, a = read_run("image_v1")
    other, second, b = read_run("boundary_v1")
    np.testing.assert_array_equal(ids, other)
    errors = []
    for i in np.unique(ids[:,0]):
        with np.load(BASE/"data/synthetic_v1/validation"/f"{i:04}.npz") as z:
            mask = facing_band(z["masks"])
            errors.append([abs(im[ids[:,0]==i][:,mask]-z["clean"][mask]).mean()
                           for im in (first, second)])
    print("Mean facing-edge L1", np.mean(errors, axis=0))
    changes = {}
    for old, new in zip(a, b):
        if old["call"] != new["call"]:
            key = (old["call"], new["call"], decision(float(old["truth"])))
            changes.setdefault(key, []).append(old["geometry"])
    for key, cases in changes.items():
        print("Old/new/reference", key, len(cases), "scans,", len(set(cases)), "pairs")


if __name__ == "__main__":
    main()

