"""Univariate diagnostics only. Simulator attributes never enter prediction."""
import csv

import numpy as np

from src.bridge_v2 import geometry
from src.stopping_bank import GROUPS, BASE
from src.stopping_score import logits


def strata(group,first,y):
    fields = []
    for n,row in enumerate(y):
        g = geometry(group,n,first+n)
        np.testing.assert_array_equal(row,np.tile(g["bridge"],2))
        for k in range(4):
            fields.append(dict(width=g["neck_px"],gap=np.digitize(g["gap_px"],[1.5,4,5.5]),
                               blur=g["blur"],flux=(2000,20000)[k//2],
                               angle=int(abs(g["angle_deg"])//9)*9))
    return fields


def diagnose(group,y,fields,methods):
    truth = y.ravel()
    rows = []
    for field in fields[0]:
        values = np.array([r[field] for r in fields])
        for value in np.unique(values):
            select = values==value
            for name,pred in methods.items():
                call = pred.ravel()
                rows.append(dict(group=group,field=field,value=value,method=name,
                                 positives=(select&truth).sum(),miss=(select&truth&~call).sum(),
                                 negatives=(select&~truth).sum(),alarm=(select&~truth&call).sum()))
    return rows


def save(path,rows):
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    out = BASE/"outputs/sensitivity_diagnosis"
    out.mkdir(exist_ok=True)
    rows = []
    for group in ("nominal","shift"):
        z,y = logits(group)
        fields = strata(group,GROUPS[group][0],y)
        rows.extend(diagnose(group,y,fields,{"frozen":z[:,:,0,-1]>=0}))
    save(out/"original.csv",rows)


if __name__=="__main__":
    main()
