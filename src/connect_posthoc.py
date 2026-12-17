"""Post hoc, descriptive only: unseen-slit alarms at matched evaluation sensitivity.

Cutoffs here use evaluation labels and must never be deployed or used for selection.
"""
import json
import numpy as np

from src.connect_score import CONNECTED, LOCK, UNSEEN, load, restore, score_all, threshold
from src.connect_bank import OUT
from src.sensitivity_diagnosis import save


def main():
    import torch
    torch.set_num_threads(8)
    models,_ = restore()
    rows = []
    for domain in ("nominal","shift"):
        s = score_all(models,load(f"unseen_{domain}"))
        for target in (.7,.8,.9):
            for method,v in s.items():
                t = threshold(v[...,CONNECTED],target)
                rows.append(dict(domain=domain,target=target,method=method,
                                 sensitivity=(v[...,CONNECTED]>=t).mean(),
                                 unseen=(v[...,UNSEEN]>=t).mean(),open=(v[...,0]>=t).mean()))
    save(OUT/"posthoc.csv",rows)
    for r in rows:
        print(r["domain"],r["target"],r["method"],round(r["sensitivity"],3),round(r["unseen"],3))


if __name__=="__main__":
    main()
