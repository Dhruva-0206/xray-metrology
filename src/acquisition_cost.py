"""Development-only acquisition policy selection using paired scene losses."""
import json
from itertools import product

import numpy as np

from src.integrated import ARMS, BUDGETS, LEVELS, OUT as BANK, load, locked, decide
from src.integrated_score import evaluate_paths
from src.sensitivity_diagnosis import save

OUT = BANK.parent/"acquisition_cost_v1"
HASH = "74289cecae1582fbcc2e7b8f33876738dad34fd0fea4fd5c069e9dbbe8819756"
DOMAINS = ("nominal","shift")
PRIMARY = (.5,5,.01)
GRID = ((.001,.005,.01,.05,.1,.5),(1,2,5,10,20),(0,.001,.005,.01,.02,.05,.1))


def policies(scores,record):
    for i,arm in enumerate(ARMS):
        for j,b in enumerate(BUDGETS):
            if not b and i:
                continue
            call,_,_ = decide(scores[:,:,i,j],j,record,.95)
            yield (arm if b else "initial")+f"_{15+b}",call,np.full(call.shape,15+b)
        for level in LEVELS:
            call,_,v = evaluate_paths(scores[:,:,i],record,level)
            yield f"{arm}_stop{int(level*100)}",call,v


def components(y,call,views):
    if not np.all(y.sum(1)==2):
        raise ValueError("Expected two positives per scene")
    return np.stack([(y&~call).sum(1)/2,(~y&call).sum(1)/2,
                     (views*y).sum(1)/2-15,(views*~y).sum(1)/2-15],axis=-1)


def loss(data,prevalence,miss,price):
    p = prevalence
    return data@np.array([p*miss,1-p,p*price,(1-p)*price])


def select(names,data,scenario):
    # [policy, domain, scene, component]. Independent domains and paired policies.
    costs = loss(data,*scenario)
    means = costs.mean((1,2))
    best = int(means.argmin())
    diff = costs-costs[best]
    se = np.sqrt(diff.var(2,ddof=1).sum(1)/data.shape[2])/data.shape[1]
    views = 15+(data[...,2:4]@np.array([scenario[0],1-scenario[0]])).mean((1,2))
    eligible = np.flatnonzero(means-means[best]<=se+1e-12)
    pick = min(eligible,key=lambda i:(views[i],means[i],names[i]))
    return pick,best,means,se,views


def interval(values,samples):
    draws = np.mean([v[ix].mean(1) for v,ix in zip(values,samples)],axis=0)
    return np.percentile(draws,[2.5,97.5])


def main():
    models,record = locked(HASH)
    OUT.mkdir(exist_ok=True,parents=True)
    banks,metrics = [],[]
    for domain in DOMAINS:
        x,y,_ = load(domain)
        with np.load(BANK/f"{domain}_scores.npz") as z:
            scores = z["scores"]
        for j,m in enumerate(models):
            np.testing.assert_array_equal(scores[...,j].ravel(),
                                          m.decision_function(x[...,j,:].reshape(-1,26)))
        results = {}
        for name,call,v in policies(scores,record):
            c = components(y,call,v)
            results[name] = c
            metrics.append(dict(domain=domain,policy=name,miss=(y&~call).sum(),
                                alarm=(~y&call).sum(),views=v.mean(),cost=loss(c,*PRIMARY).mean()))
        banks.append(results)
    names = list(banks[0])
    data = np.array([[bank[name] for bank in banks] for name in names])
    save(OUT/"domains.csv",metrics)
    sweep = []
    for scenario in product(*GRID):
        i,j,means,se,v = select(names,data,scenario)
        sweep.append(dict(prevalence=scenario[0],miss_cost=scenario[1],view_cost=scenario[2],
                          selected=names[i],minimum=names[j],cost=means[i],views=v[i],
                          minimum_cost=means[j],paired_se=se[i]))
    save(OUT/"sweep.csv",sweep)
    i,j,means,se,v = select(names,data,PRIMARY)
    costs = loss(data,*PRIMARY)
    rng = np.random.default_rng(51902)
    samples = rng.integers(data.shape[2],size=(2,5000,data.shape[2]))
    rows = []
    for k,name in enumerate(names):
        lo,hi = interval(costs[k]-costs[i],samples)
        base = loss(data[k],PRIMARY[0],PRIMARY[1],0).mean()
        initial = loss(data[names.index("initial_15")],PRIMARY[0],PRIMARY[1],0).mean()
        rows.append(dict(policy=name,views=v[k],cost=means[k],paired_se=se[k],
                         eligible=int(means[k]-means[j]<=se[k]+1e-12),
                         delta=means[k]-means[i],lo=lo,hi=hi,
                         break_even=(initial-base)/(v[k]-15) if v[k]>15 else None))
    save(OUT/"primary.csv",sorted(rows,key=lambda r:r["cost"]))
    choice = dict(integrated_sha256=HASH,domains=list(DOMAINS),prevalence=PRIMARY[0],
                  miss_cost=PRIMARY[1],false_alarm_cost=1,extra_view_cost=PRIMARY[2],
                  rule="fewest views within one paired SE, then cost, then name",
                  minimum=names[j],selected=names[i])
    (OUT/"selection.json").write_text(json.dumps(choice,indent=2))
    print(choice)


if __name__=="__main__":
    main()
