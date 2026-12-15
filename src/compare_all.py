"""Summarize paired synthetic validation results after scoring all four runs."""
import json
import numpy as np
from src.boundary import facing_band
from src.compare_edges import read_run
from src.decisions import BASE, decision


def main():
    out = BASE/"outputs/combined_v1"
    residuals = json.loads((out/"residuals.json").read_text())
    reference, _, baseline = read_run("image_v1")
    report = {}
    for model in ("image", "boundary", "projection", "combined"):
        ids, images, rows = read_run(model+"_v1")
        np.testing.assert_array_equal(reference, ids)
        edges = []
        for i in np.unique(ids[:,0]):
            with np.load(BASE/"data/synthetic_v1/validation"/f"{i:04}.npz") as z:
                band = facing_band(z["masks"])
                edges.append(abs(images[ids[:,0]==i][:,band]-z["clean"][band]).mean())
        summary = json.loads((BASE/"outputs"/(model+"_v1")/"summary.json").read_text())
        stats = summary["cnn"]
        assert summary["threshold"] == 6 and stats["review"] == 0
        changes = [(a["call"],b["call"],decision(float(a["truth"])))
                   for a,b in zip(baseline,rows) if a["call"] != b["call"]]
        stats.update(epoch=summary["epoch"], facing_mae=float(np.mean(edges)),
                     projection_residual=residuals[model],
                     corrected=sum(b==t for a,b,t in changes),
                     introduced=sum(a==t for a,b,t in changes))
        report[model] = stats
        print(model, stats["facing_mae"], stats["corrected"], stats["introduced"])
    (out/"comparison.json").write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
