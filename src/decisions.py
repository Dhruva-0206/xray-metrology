"""Run python -m src.decisions from the project root."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from src.pilot import gap

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs/image_v1"
CUTOFF = 6.0


def decision(width):
    if width is None:
        return "review"
    return "pass" if width >= CUTOFF else "fail"


def summarize(rows):
    errors = [r["width"]-r["truth"] for r in rows if r["width"] is not None]
    return dict(scans=len(rows), true_fail=sum(r["truth"] < CUTOFF for r in rows),
                true_pass=sum(r["truth"] >= CUTOFF for r in rows),
                false_pass=sum(r["truth"] < CUTOFF and r["call"] == "pass" for r in rows),
                false_fail=sum(r["truth"] >= CUTOFF and r["call"] == "fail" for r in rows),
                review=len(rows)-len(errors),
                bias=float(np.mean(errors)) if errors else None,
                mae=float(np.mean(np.abs(errors))) if errors else None,
                image_l1=float(np.mean([r["l1"] for r in rows])))


def run(out=OUT):
    root = BASE / "data/synthetic_v1"
    with np.load(out/"validation.npz") as z:
        ids, images, epoch = z["ids"], z["images"], int(z["epoch"])
    assert images.shape == (512,128,128) and np.isfinite(images).all()
    with (root/"manifest.csv").open() as f:
        val = [r for r in csv.DictReader(f) if r["split"] == "validation"]
    assert np.array_equal(ids, [(int(r["id"]),int(r["scan"])) for r in val])
    records = []
    for (i,j), cnn, r in zip(ids,images,val):
        with np.load(root/"validation"/f"{i:04}.npz") as z:
            truth = float(z["continuous_px"])
            clean, fbp = z["clean"], z[f"fbp_{j}"]
        for method, im in [("fbp",fbp), ("gaussian",gaussian_filter(fbp,1)), ("cnn",cnn)]:
            width, status = gap(im >= .5)
            if method != "cnn":
                assert status == r[method+"_status"]
                assert width is None or int(r[method+"_px"]) == width
            records.append(dict(geometry=i,scan=j,method=method,truth=truth,
                                width=width,status=status,call=decision(width),
                                l1=float(np.mean(np.abs(im-clean)))))
    with (out/"decisions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    report = dict(epoch=epoch, threshold=CUTOFF)
    for m in ("fbp","gaussian","cnn"):
        report[m] = summarize([r for r in records if r["method"] == m])
    result = json.dumps(report, indent=2)
    print(result)
    (out/"summary.json").write_text(result)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--boundary", action="store_true")
    group.add_argument("--projection", action="store_true")
    args = parser.parse_args()
    run(OUT.with_name("projection_v1") if args.projection else OUT.with_name("boundary_v1") if args.boundary else OUT)
