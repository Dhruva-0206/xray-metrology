"""Controlled grid-phase and threshold sensitivity checks for V1."""
import csv
import numpy as np
from src.measurement_audit import OUT
from src.measure import measure, METHODS


def main():
    x=np.arange(128)
    with (OUT/"phase.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["truth","phase",*METHODS])
        for width in (5.25,5.75,5.95,6.,6.05,6.25,6.75):
            for phase in np.arange(32)/32:
                a=60+phase
                p=np.clip(a+.5-x,0,1)+np.clip(x-a-width+.5,0,1)
                result,status=measure(np.tile(p,(128,1)))
                assert status=="ok"
                w.writerow([width,phase,*[result[m][0] for m in METHODS]])
    with (OUT/"cases.csv").open() as f:
        rows=list(csv.DictReader(f))
    with (OUT/"sensitivity.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("source method threshold true_fail true_pass false_pass false_fail reviews".split())
        for s in sorted(set(r["source"] for r in rows)):
            for m in METHODS:
                selected=[r for r in rows if r["source"]==s and r["method"]==m]
                truth=np.array([float(r["truth"]) for r in selected])
                pred=np.array([float(r["width"] or "nan") for r in selected])
                for t in (5.5,5.75,6,6.25,6.5):
                    fp=((truth<t)&(pred>=t)).sum()
                    fn=((truth>=t)&(pred<t)).sum()
                    w.writerow([s,m,t,(truth<t).sum(),(truth>=t).sum(),fp,fn,np.isnan(pred).sum()])
                    if s=="image" and m in ("linear","integer"):
                        print(m,t,fp+fn)


if __name__=="__main__":
    main()
