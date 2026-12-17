"""Sequential angle replay. Selection sees forecasts and revealed views only."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np
from scipy.special import softmax

from src.adaptive_bank import FIRST, N, OUT, VISIBLE
from src.shape_mix import propose, nll, support

POLICIES = ("adaptive","uniform","static")+tuple(f"random{i}" for i in range(10))
BUDGETS = (0,1,2,3,5,10)


def uniform(seen):
    # Split a widest circular gap. Spread tied insertions across the arc.
    a = np.sort(list(seen))
    widths = np.diff(np.r_[a,a[0]+120])
    candidates = (a[widths==widths.max()]+widths.max()//2)%120
    extra = np.array(sorted(set(seen)-set(VISIBLE)))
    if not len(extra):
        return int(candidates[0])
    d = abs(candidates[:,None]-extra)
    return int(candidates[np.minimum(d,120-d).min(1).argmax()])


def utility(root,cost):
    # Temper nuisance likelihood by number of observed views (cost is mean NLL).
    opened = np.arange(12)%4==0
    w = np.empty(12)
    w[opened] = softmax(-cost[opened])
    w[~opened] = -softmax(-cost[~opened])
    delta = np.einsum("i,ijk->jk",w,root)
    return np.square(delta).sum(0)


def replay(policy,root,mu,read,order,steps=10,halt=None):
    seen = set(VISIBLE)
    current = nll(mu[:,:,VISIBLE],read(VISIBLE))
    prior = float(support(current))
    frozen = utility(root,current/len(seen))
    history = []
    for step in range(steps):
        if halt is not None and halt(prior,history):
            break
        if policy=="uniform":
            j = uniform(seen)
        elif policy.startswith("random"):
            j = int(order[step])
        elif policy in ("adaptive","static"):
            value = frozen.copy() if policy=="static" else utility(root,current/len(seen))
            value[list(seen)] = -np.inf
            j = int(value.argmax())
        else:
            raise ValueError(policy)
        if j in seen or not 0<=j<120:
            raise ValueError("Unavailable view")
        seen.add(j)
        current += nll(mu[:,:,j],read(j))
        history.append((j,float(support(current))-prior))
    return prior,history


def run(entry):
    key = entry["key"]
    path = OUT/f"{key}.npz"
    if sha256(path.read_bytes()).hexdigest()!=entry["sha256"]:
        raise ValueError("Bank changed")
    rows = []
    with np.load(path) as z:
        counts = z["counts"]
        for k,image in enumerate(z["images"]):
            flux = (2000,20000)[k//2]
            mu,initial,_,_ = propose(image,float(z["blur"]),flux,np.random.default_rng(0))
            root = np.sqrt(mu)
            for p,policy in enumerate(POLICIES):
                order = np.random.default_rng([41802,key,k,p]).permutation(
                    np.setdiff1d(np.arange(120),VISIBLE))
                prior,history = replay(policy,root,mu,lambda j:counts[k][:,j],order)
                rows.append(dict(key=key,case=k,flux=flux,policy=policy,image=initial,prior=prior,
                                 **{f"angle{i}":j for i,(j,_) in enumerate(history,1)},
                                 **{f"delta{i}":d for i,(_,d) in enumerate(history,1)}))
    return rows


def main():
    entries = json.loads((OUT/"manifest.json").read_text())
    if [e["key"] for e in entries]!=list(range(FIRST,FIRST+N)):
        raise ValueError("Scene order")
    with ProcessPoolExecutor(4) as pool,(OUT/"paths.csv").open("w",newline="") as f:
        for n,rows in enumerate(pool.map(run,entries)):
            if n==0:
                writer = csv.DictWriter(f,fieldnames=rows[0])
                writer.writeheader()
            writer.writerows(rows)
            if n%40==39:
                print(n+1,flush=True)


if __name__=="__main__":
    main()
