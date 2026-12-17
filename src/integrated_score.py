"""Locked prefix evaluation and paired scene comparisons."""
import sys
import json

from src.freeze import predict
from src.sensitivity_score import LOCK as OLD
from src.stopping_bank import frozen

import numpy as np

from src.integrated import ARMS, BUDGETS, LEVELS, OUT, SETS, decide, inspect, load, locked
from src.integrated_bank import network, random_order, simulate
from src.sensitivity_diagnosis import save
from src.stopping_score import reliability


def evaluate_paths(scores,record,level):
    calls,p,h = [np.stack(v,axis=-1) for v in zip(*[
        decide(scores[...,j],j,record,level) for j in range(len(BUDGETS))])]
    idx = h.argmax(-1) if level else np.full(scores.shape[:-1],len(BUDGETS)-1)
    return (np.take_along_axis(calls,idx[...,None],axis=-1)[...,0],
            np.take_along_axis(p,idx[...,None],axis=-1)[...,0],15+np.array(BUDGETS)[idx])


def outcomes(y,call,views):
    return np.stack((y&~call,~y&call,views),axis=-1).sum(1)


def compare(meta,values,base,samples):
    delta = values-base
    delta = np.column_stack((delta[:,:2],delta[:,0]+delta[:,1],delta[:,2]/(4*len(values))))
    ci = np.percentile(delta[samples].sum(1),[2.5,97.5],axis=0)
    return [dict(**meta,metric=name,delta=delta[:,j].sum(),lo=ci[0,j],hi=ci[1,j])
            for j,name in enumerate(("miss","alarm","errors","views"))]


def verify(group,models,record,net,angles,results):
    # Regenerate raw cases and run single-image inference, without a cached reconstruction.
    first,n = SETS[group]
    checked = 0
    for scene in (0,n//2,n-1):
        key = first+scene
        _,bank,blur,_ = simulate((group,key,scene))
        for k in range(4):
            for i,arm in enumerate(ARMS):
                seen = []

                def read(j):
                    seen.append(j)
                    return bank[k,:,j]

                history,path = inspect(read,(2000,20000)[k//2],blur,net,models,record,
                                       arm,.95,random_order(key,k))
                call,_,views = results[arm,.95]
                size = views[scene,k]
                if (seen!=path or seen!=angles[scene,k,i,:size].tolist()
                        or history[-1][:2]!=(size,call[scene,k])):
                    raise ValueError((key,k,arm,history[-1],size,call[scene,k],seen))
                checked += 1
    print(group,checked,"live traces passed")


def main():
    models,record = locked(sys.argv[1])
    net = network()
    summary,paired,checkpoints,legacy = [],[],[],[]
    for group in ("nominal","shift"):
        x,y,angles = load(group)
        samples = np.random.default_rng(51901).integers(len(y),size=(5000,len(y)))
        results = {}
        scores = np.stack([m.decision_function(x[...,j,:].reshape(-1,26)).reshape(x.shape[:3])
                           for j,m in enumerate(models)],axis=-1)
        np.savez(OUT/f"{group}_scores.npz",scores=scores)
        thin = np.arange(len(y))%5==0
        for i,arm in enumerate(ARMS):
            for j,b in enumerate(BUDGETS):
                pred,_,_ = decide(scores[:,:,i,j],j,record,.95)
                checkpoints.append(dict(group=group,arm=arm,views=15+b,
                                        misses=(y&~pred).sum(),alarms=(~y&pred).sum()))
            for level in (0,*LEVELS):
                call,p,v = evaluate_paths(scores[:,:,i],record,level)
                results[arm,level] = call,p,v
                full = results[arm,0][0]
                meta = dict(group=group,arm=arm,level=level)
                summary.append(dict(**meta,views=v.mean(),early=(v<25).sum(),miss=(y&~call).sum(),
                                    alarm=(~y&call).sum(),changed=(full!=call).sum(),
                                    new_miss=(y&full&~call).sum(),fixed_miss=(y&~full&call).sum(),
                                    early_errors=((v<25)&(y!=call)).sum(),
                                    thin_miss=(y[thin]&~call[thin]).sum(),
                                    brier=np.mean((p-y)**2),ece=reliability(p,y)))
                if level:
                    paired.extend(compare(dict(**meta,baseline="own_full"),outcomes(y,call,v),
                                          outcomes(y,full,np.full_like(v,25)),samples))
        call,_,v = results["adaptive",.95]
        for arm in ARMS[1:]:
            other,_,w = results[arm,.95]
            paired.extend(compare(dict(group=group,arm="adaptive",level=.95,baseline=arm),
                                  outcomes(y,call,v),outcomes(y,other,w),samples))
        first,_,_ = decide(scores[:,:,0,0],0,record,.95)
        paired.extend(compare(dict(group=group,arm="adaptive",level=.95,baseline="initial15"),
                              outcomes(y,call,v),outcomes(y,first,np.full_like(v,15)),samples))
        # Secondary comparison with the previous calibrated full-budget baseline.
        threshold = json.loads(OLD.read_text())["thresholds"]["frozen"]
        old_x = x[:,:,0,-1,:3].reshape(-1,3)
        old = predict(old_x,frozen()["10"]).reshape(y.shape)>=threshold
        legacy.append(dict(group=group,threshold=threshold,miss=(y&~old).sum(),
                           alarm=(~y&old).sum(),thin_miss=(y[thin]&~old[thin]).sum()))
        paired.extend(compare(dict(group=group,arm="adaptive",level=.95,baseline="legacy_full"),
                              outcomes(y,call,v),outcomes(y,old,np.full_like(v,25)),samples))
        verify(group,models,record,net,angles,results)
    save(OUT/"legacy.csv",legacy)
    save(OUT/"summary.csv",summary)
    save(OUT/"paired.csv",paired)
    save(OUT/"checkpoints.csv",checkpoints)


if __name__=="__main__":
    main()
