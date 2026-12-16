"""Compare frozen validation images without touching calibration or test."""
import csv
from collections import defaultdict
import numpy as np
from scipy.ndimage import gaussian_filter
from src.compare_edges import read_run
from src.decisions import BASE, decision
from src.measure import measure, METHODS
from src.pilot import gap, backproject

OUT = BASE/"outputs/measurement_v1"


def main():
    OUT.mkdir(exist_ok=True)
    models = {s:read_run(s+"_v1") for s in ("image","boundary","projection","combined")}
    ids = models["image"][0]
    np.testing.assert_array_equal(ids, np.array([(i,j) for i in range(448,512) for j in range(8)]))
    for other,_,_ in models.values():
        np.testing.assert_array_equal(ids,other)
    groups = defaultdict(list)

    def record(source, a, j):
        estimates, status = measure(a)
        integer, _ = gap(a>=.5)
        if status=="ok":
            assert estimates["integer"][0] == integer
        for method in METHODS:
            w,row,l,r = estimates.get(method,(None,)*4)
            groups[source,method].append((i,j,truth,w,row,l,r,status,decision(w)))

    for k,(i,j) in enumerate(ids):
        if j==0:
            with np.load(BASE/"data/synthetic_v1/validation"/f"{i:04}.npz") as z:
                truth=float(z["continuous_px"])
                record("clean",z["clean"],-1)
                for stride in (2,1):
                    record(f"ideal{60//stride}",backproject(z["ideal"][:,::stride],
                                                           z["theta"][::stride]),-1)
                images = [z[f"fbp_{n}"] for n in range(8)]
        record("fbp",images[j],j)
        record("gaussian",gaussian_filter(images[j],1),j)
        for name,(_,images_out,_) in models.items():
            record(name,images_out[k],j)

    with (OUT/"cases.csv").open("w",newline="") as f, (OUT/"summary.csv").open("w",newline="") as g:
        cases,summary = csv.writer(f),csv.writer(g)
        cases.writerow("source method id scan truth width row left right status call".split())
        summary.writerow("source method n mae bias false_pass false_fail review".split())
        for (source,method),rows in groups.items():
            cases.writerows((source,method,*r) for r in rows)
            errors=[w-t for _,_,t,w,*_ in rows if w is not None]
            fp=sum(decision(r[2])=="fail" and r[-1]=="pass" for r in rows)
            fn=sum(decision(r[2])=="pass" and r[-1]=="fail" for r in rows)
            summary.writerow([source,method,len(rows),np.mean(np.abs(errors)),np.mean(errors),
                              fp,fn,len(rows)-len(errors)])


if __name__=="__main__":
    main()
