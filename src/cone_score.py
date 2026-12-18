"""3D cone-beam check: how much of the ideal observer's within-pair advantage does a learned 3D
classifier keep, and how does that compare with 2D? (docs/cone_protocol.md)

python -m src.cone_score dev          development comparison on dev banks (cutoffs on the evaluated set)
python -m src.cone_score --lock       train the classifier, fix the cutoffs on calibration
python -m src.cone_score <lock hash>  score the test sets once
"""
import json
import sys
from hashlib import sha256
import numpy as np

from src.cone_bank import CUTS, HELD, OUT, PN, PU, PV, POS, TRAIN
from src.sensitivity_diagnosis import save

LOCK = OUT.parents[1]/"docs/cone_lock.json"
SEEDS = (0,1,2)
EPOCHS = 12
GROUPS = {"held":list(HELD),"varied":[4,5],"central":[3],"open":[0]}
NECK = np.ix_(abs(PN)<=4,abs(PV)<=4,abs(PU)<=8)     # 9 x 17 x 33 voxels around the neck
REFERENCE_2D = dict(held_2afc=.8675,held_ideal=.9666666666666667)   # final study, standard condition


def load(name):
    with np.load(OUT/f"{name}.npz") as z:
        return {k:z[k] for k in z.files}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def crop(p):
    return p[...,NECK[0],NECK[1],NECK[2]].astype("f")


def inputs(p):
    """(scene, flux, variant, n, v, u) -> (N, 2, n, v, u): reconstruction plus a flux channel."""
    s,f,k = p.shape[:3]
    flux = np.broadcast_to(np.array([-1.,1.],dtype="f")[None,:,None,None,None,None,None],(s,f,k,1)+p.shape[-3:])
    return np.concatenate([p[:,:,:,None],flux],axis=3).reshape(s*f*k,2,*p.shape[-3:])


def network():
    """Two 3D convolution blocks and a position-aware linear read-out. Global pooling discards
    where material sits and did not train in development; this head keeps the voxel layout."""
    import torch.nn as nn
    def block(i,o,s):
        return nn.Sequential(nn.Conv3d(i,o,3,stride=s,padding=1),nn.BatchNorm3d(o),nn.ReLU())
    return nn.Sequential(block(2,16,1),block(16,16,(1,2,2)),nn.Flatten(),nn.Dropout(.3),
                         nn.Linear(16*9*9*17,1))


def fit(x,y,seed=0,epochs=EPOCHS):
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = network()
    opt = torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-2)
    X,Y = torch.from_numpy(x),torch.from_numpy(y.astype("f"))
    for _ in range(epochs):
        model.train()
        for idx in np.array_split(rng.permutation(len(x)),len(x)//64):
            b = X[idx]
            if rng.random()<.5:
                b = b.flip(-1)                       # swap the two joints
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(b)[:,0],Y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


def predict(models,x):
    import torch
    with torch.inference_mode():
        out = [np.mean([(m(b)[:,0]+m(b.flip(-1))[:,0]).numpy()/2 for m in models],axis=0)
               for b in torch.from_numpy(x).split(512)]
    return np.concatenate(out)


def placement(p):
    """Mean reconstructed density in the neck core: reads where material sits, not whether it connects."""
    core = np.ix_(abs(PN)<=1,abs(PV)<=1.5,abs(PU)<=1.5)
    return p[...,core[0],core[1],core[2]].astype("f").mean((-3,-2,-1))


def scores(models,d):
    p = d["patches"]
    return {"patch":predict(models,inputs(crop(p))).reshape(p.shape[:3]),"placement":placement(p)}


def threshold(positive,target=.8):
    q = np.sort(np.asarray(positive).ravel())
    return float(q[-int(np.ceil(target*len(q)))])


def per_scene(s,llr,cut):
    """Per-scene measures; s is (scene, flux, variant), llr is (scene, flux, cut, 2)."""
    hit = s>=cut
    out = {"sensitivity":hit[...,POS].mean((1,2))}
    for g,idx in GROUPS.items():
        out[g] = hit[...,idx].mean((1,2))
    ideal = llr[...,0]>llr[...,1]
    for g in ("held","central","varied"):
        cols = [list(CUTS).index(j) for j in GROUPS[g]]
        rank = np.stack([(s[...,1]>s[...,j])+.5*(s[...,1]==s[...,j]) for j in GROUPS[g]],-1)
        out[g+"_2afc"] = rank.mean((1,2))
        out[g+"_ideal"] = ideal[...,cols].mean((1,2))
        out[g+"_gap"] = out[g+"_ideal"]-out[g+"_2afc"]
    return out


def fraction(m):
    return (m["held_2afc"]-.5)/(m["held_ideal"]-.5)


def dev():
    import torch
    torch.set_num_threads(16)
    p = crop(load("dev_train")["patches"][:,:,TRAIN])
    models = [fit(inputs(p),np.tile(POS[TRAIN],p.shape[0]*2),seed=0)]
    rows = []
    for name in ("dev_mid","dev_off"):
        e = load(name)
        for method,s in scores(models,e).items():
            r = {k:float(v.mean()) for k,v in per_scene(s,e["llr"],threshold(s[...,POS])).items()}
            r["held_fraction"] = fraction(r)
            rows.append(dict(set=name,method=method,**r))
            print(name,method,*(f"{k}={r[k]:.3f}" for k in ("sensitivity","held","central","open",
                  "held_2afc","held_ideal","held_fraction")),flush=True)
    save(OUT/"dev.csv",rows)


def lock():
    import torch
    torch.set_num_threads(16)
    if LOCK.exists():
        raise FileExistsError(LOCK)
    p = crop(load("train")["patches"][:,:,TRAIN])
    x,y = inputs(p),np.tile(POS[TRAIN],p.shape[0]*2)
    del p
    models = []
    for s in SEEDS:
        path = OUT/f"model_seed{s}.pt"
        if path.exists():
            # Resume an interrupted lock run; no lock exists yet, so these were never calibrated or scored.
            m = network()
            m.load_state_dict(torch.load(path))
            m.eval()
            print("reused",path.name,flush=True)
        else:
            m = fit(x,y,seed=s)
            torch.save(m.state_dict(),path)
        models.append(m)
    cal = scores(models,load("cal"))
    record = dict(target=.8,cutoffs={k:threshold(v[...,POS]) for k,v in cal.items()},
                  calibration_scores=sha256(np.concatenate([v.ravel() for v in cal.values()]).tobytes()).hexdigest(),
                  files={p.name:digest(p) for p in sorted(OUT.glob("model_seed*.pt"))})
    with LOCK.open("x") as f:
        json.dump(record,f,indent=2)
    print(sha256(LOCK.read_bytes()).hexdigest())


def restore():
    import torch
    record = json.loads(LOCK.read_text())
    models = []
    for s in SEEDS:
        path = OUT/f"model_seed{s}.pt"
        if digest(path)!=record["files"][path.name]:
            raise ValueError("Changed "+path.name)
        m = network()
        m.load_state_dict(torch.load(path))
        m.eval()
        models.append(m)
    return models,record


def main(expected):
    import torch
    torch.set_num_threads(16)
    if digest(LOCK)!=expected:
        raise ValueError("Wrong cone lock")
    models,record = restore()
    cal = scores(models,load("cal"))
    if sha256(np.concatenate([v.ravel() for v in cal.values()]).tobytes()).hexdigest()!=record["calibration_scores"]:
        raise ValueError("Calibration scores changed")
    per,summary = {},[]
    for domain in ("mid","off"):
        d = load("test_"+domain)
        for method,s in scores(models,d).items():
            r = per_scene(s,d["llr"],record["cutoffs"][method])
            per[domain,method] = r
            row = dict(domain=domain,method=method,scenes=len(s),**{k:float(v.mean()) for k,v in r.items()})
            row["held_fraction"] = fraction(row)
            summary.append(row)
    # Whole-scene bootstrap within each domain; the same draws serve every quantity.
    rng = np.random.default_rng(203999)
    draws = {dom:rng.integers(0,len(per[dom,"patch"]["held"]),size=(5000,len(per[dom,"patch"]["held"])))
             for dom in ("mid","off")}

    def interval(value,doms):
        point = np.mean([value(dom,slice(None)) for dom in doms])
        boot = np.mean([value(dom,draws[dom]) for dom in doms],axis=0)
        return dict(zip(("estimate","lo","hi"),(point,*np.percentile(boot,[2.5,97.5]))))

    def mean(dom,i,v):
        return v[i].mean(-1)

    rows = []
    for label,doms in (("pooled",("mid","off")),("mid",("mid",)),("off",("off",))):
        for method in ("patch","placement"):
            for key in ("held_gap","central_gap","held_2afc","held_ideal","sensitivity","held","open"):
                rows.append(dict(domain=label,method=method,quantity=key,
                                 **interval(lambda dom,i:mean(dom,i,per[dom,method][key]),doms)))
            rows.append(dict(domain=label,method=method,quantity="held_fraction",
                             **interval(lambda dom,i:(per[dom,method]["held_2afc"][i].mean(-1)-.5)
                                        /(per[dom,method]["held_ideal"][i].mean(-1)-.5),doms)))
        for key in ("held_gap","held","sensitivity"):
            rows.append(dict(domain=label,method="patch_minus_placement",quantity=key,
                             **interval(lambda dom,i:mean(dom,i,per[dom,"patch"][key]-per[dom,"placement"][key]),doms)))
    save(OUT/"summary.csv",summary)
    save(OUT/"intervals.csv",rows)
    for r in rows:
        if r["domain"]=="pooled":
            print(r["method"],r["quantity"],round(r["estimate"],4),[round(r["lo"],4),round(r["hi"],4)])


if __name__=="__main__":
    arg = sys.argv[1]
    if arg=="dev":
        dev()
    elif arg=="--lock":
        lock()
    else:
        main(arg)
