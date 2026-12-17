"""One-use synthetic V3 holdout. No model fitting on these samples."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np

from src.acquisition_cost import PRIMARY, HASH
from src.bridge_v2 import layout
from src.integrated import SETS as INTEGRATED
from src.integrated_bank import BASE, ARMS, network, simulate, extract
from src.sensitivity_bank import SETS as DETECTOR
from src.stopping_bank import GROUPS
from src.selected_detector import SELECTION

OUT = BASE/"outputs/final_v3"
GROUP = {"nominal":70000,"shift":71000}
N = 400


def check():
    old = {key for _,_,key in layout()}
    old.update(range(10000,10480))
    old.update(range(20000,20480))
    old.update(range(30000,30320))
    for splits in (GROUPS,DETECTOR,INTEGRATED):
        for start,size in splits.values():
            old.update(range(start,start+size))
    keys = [k for start in GROUP.values() for k in range(start,start+N)]
    if len(set(keys))!=len(keys) or set(keys)&old or N%40:
        raise ValueError("Invalid split")
    choice = json.loads(SELECTION.read_text())
    if (choice["selected"]!="initial_15" or choice["integrated_sha256"]!=HASH
            or choice["domains"]!=list(GROUP) or choice["false_alarm_cost"]!=1
            or tuple(choice[k] for k in ("prevalence","miss_cost","extra_view_cost"))!=PRIMARY):
        raise ValueError("Frozen selection differs")


def main():
    import torch
    from src.integrated import locked
    check()
    locked(HASH)
    net = network()
    OUT.mkdir(exist_ok=False)
    manifest = {}
    with ProcessPoolExecutor(4) as pool,torch.inference_mode():
        for group,first in GROUP.items():
            X,Y,A = [],[],[]
            for start in range(0,N,20):
                jobs = []
                specs = [(group,first+n,n) for n in range(start,start+20)]
                for (_,key,_),(x,counts,blur,y) in zip(specs,pool.map(simulate,specs)):
                    images = net(torch.from_numpy(x[:,None])).numpy()[:,0]
                    jobs.append((key,images,counts,blur,ARMS))
                    Y.append(np.tile(y,2))
                for features,angles in pool.map(extract,jobs):
                    X.append(features)
                    A.append(angles)
                print(group,len(X),flush=True)
            path = OUT/f"{group}.npz"
            np.savez(path,X=X,y=Y,angles=A,keys=np.arange(first,first+N))
            manifest[group] = sha256(path.read_bytes()).hexdigest()
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2))


if __name__=="__main__":
    main()
