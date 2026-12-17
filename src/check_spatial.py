"""Check spatial replay, project requirements and aggregate evidence."""
import csv
from importlib.metadata import version

import numpy as np
from packaging.requirements import Requirement

from src import pcb_spatial
from src.reproduce_v3 import BASE, compare, digest


def main():
    dest = BASE/"outputs/spatial_check_v3"
    dest.mkdir(exist_ok=False)
    for name in ("requirements.txt","requirements-active.txt"):
        for line in (BASE/name).read_text().splitlines():
            if line and not line.startswith(("#","-")):
                req = Requirement(line)
                if version(req.name) not in req.specifier:
                    raise ValueError(line)
                print(req.name,version(req.name),flush=True)
    pcb_spatial.main(dest)
    for name in ("layers.csv","errors.csv"):
        print(name,compare(BASE/"outputs/pcb_spatial_v3"/name,dest/name),digest(dest/name))
    with (dest/"layers.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (dest/"errors.csv").open() as f:
        errors = list(csv.DictReader(f))
    for method in ("disk","intensity"):
        subset = [r for r in rows if r["model"]==method]
        n,p,tp,refs,edges,matched = [sum(int(r[k]) for r in subset)
                                    for k in ("labels","pred","tp","refs","edges","matched")]
        v = [float(r["error"]) for r in errors if r["model"]==method]
        if n!=422 or matched!=len(v):
            raise ValueError("Incomplete spatial score")
        print(method,n,p,tp,refs,edges,matched,"F1",2*tp/(n+p),"MAE",np.mean(np.abs(v)))


if __name__=="__main__":
    main()
