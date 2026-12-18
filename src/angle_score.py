"""Do targeted projections help the improved connectivity classifier?

python -m src.angle_score --lock       train one classifier per arm, cut on pooled calibration
python -m src.angle_score <lock hash>  score the test sets once
"""
import json
import sys
from hashlib import sha256
import numpy as np

from src.angle_bank import ARMS, OUT
from src.connect_train import fit, inputs, network, predict
from src.sensitivity_diagnosis import save
from src.varied_bank import CUTS, HELD, POS, TRAIN

LOCK = OUT.parents[1]/"docs/angle_lock.json"
SEEDS = (0,1)
GROUPS = {"held":list(HELD),"varied":[5,6,7,8],"central":[2],"open":[0],"flank":[3]}
CONTRASTS = {"primary":("targeted20","repeat20"),"targeted":("targeted20","base15"),
             "uniform":("uniform20","base15"),"placement":("targeted20","uniform20"),
             "repeat":("repeat20","base15")}


def load(name):
    with np.load(OUT/f"{name}.npz") as z:
        return {k:z[k] for k in z.files}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def threshold(positive,target=.8):
    q = np.sort(np.asarray(positive).ravel())
    return float(q[-int(np.ceil(target*len(q)))])


def score(models,d):
    """Scores (scene, flux, variant) per arm."""
    out = {}
    for a,arm in enumerate(ARMS):
        p = d["patches"][:,a].astype("f")
        x = inputs(p,[0,1])
        out[arm] = np.mean([predict(m,x) for m in models[arm]],axis=0).reshape(p.shape[:3])
    return out


def calibration(models):
    return [score(models,load(n)) for n in ("cal_nominal","cal_shift")]


def lock():
    import torch
    torch.set_num_threads(8)
    if LOCK.exists():
        raise FileExistsError(LOCK)
    train = load("train")
    y = np.tile(POS[TRAIN],train["patches"].shape[0]*2)
    models = {}
    for a,arm in enumerate(ARMS):
        x = inputs(train["patches"][:,a].astype("f"),[0,1])
        models[arm] = []
        for s in SEEDS:
            path = OUT/f"{arm}_seed{s}.pt"
            if path.exists():
                # Resume an interrupted lock run. No lock exists yet (checked below with mode "x"),
                # so these models have never been calibrated or scored.
                m = network(3)
                m.load_state_dict(torch.load(path))
                m.eval()
                print("reused",path.name,flush=True)
            else:
                m = fit(x,y,seed=s)
                torch.save(m.state_dict(),path)
            models[arm].append(m)
        del x
    cal = calibration(models)
    record = dict(target=.8,offsets_deg=[-12,-6,0,6,12],
                  cutoffs={arm:threshold(np.concatenate([c[arm][...,POS].ravel() for c in cal])) for arm in ARMS},
                  calibration_scores=sha256(np.concatenate([c[arm].ravel() for c in cal for arm in ARMS]).tobytes()).hexdigest(),
                  files={p.name:digest(p) for p in sorted(OUT.glob("*_seed*.pt"))})
    with LOCK.open("x") as f:
        json.dump(record,f,indent=2)
    print(sha256(LOCK.read_bytes()).hexdigest())


def restore():
    import torch
    record = json.loads(LOCK.read_text())
    models = {}
    for arm in ARMS:
        models[arm] = []
        for s in SEEDS:
            path = OUT/f"{arm}_seed{s}.pt"
            if digest(path)!=record["files"][path.name]:
                raise ValueError("Changed "+path.name)
            m = network(3)
            m.load_state_dict(torch.load(path))
            m.eval()
            models[arm].append(m)
    return models,record


def interval(d,rng):
    boots = np.stack([rng.choice(x,size=(5000,len(x))).mean(1) for x in d])
    return np.mean([x.mean() for x in d]),*np.percentile(boots.mean(0),[2.5,97.5])


def main(expected):
    import torch
    torch.set_num_threads(8)
    if digest(LOCK)!=expected:
        raise ValueError("Wrong angle lock")
    models,record = restore()
    cal = calibration(models)
    if sha256(np.concatenate([c[arm].ravel() for c in cal for arm in ARMS]).tobytes()).hexdigest()!=record["calibration_scores"]:
        raise ValueError("Calibration scores changed")
    summary,per = [],{}
    for domain in ("nominal","shift"):
        d = load("test_"+domain)
        scores = score(models,d)
        for a,arm in enumerate(ARMS):
            s = scores[arm]
            hit = s>=record["cutoffs"][arm]
            ideal = d["llr"][:,a,...,0]>d["llr"][:,a,...,1]          # scene, flux, cut
            row = dict(domain=domain,arm=arm,scenes=len(s),sensitivity=hit[...,POS].mean())
            per[domain,arm,"sensitivity"] = hit[...,POS].mean((1,2))
            for g,idx in GROUPS.items():
                row[g] = hit[...,idx].mean()
                per[domain,arm,g] = hit[...,idx].mean((1,2))
            for g in ("held","central","varied"):
                cols = [list(CUTS).index(j) for j in GROUPS[g]]
                rank = np.mean([(s[...,1]>s[...,j])+.5*(s[...,1]==s[...,j]) for j in GROUPS[g]],axis=0)
                row[g+"_2afc"] = rank.mean()
                row[g+"_ideal"] = ideal[...,cols].mean()
                per[domain,arm,g+"_ideal"] = ideal[...,cols].mean((1,2))
                per[domain,arm,g+"_2afc"] = rank.mean(1)
            summary.append(row)
    rng = np.random.default_rng(190905)
    paired = []
    for name,(arm,ref) in CONTRASTS.items():
        for metric in ("held","sensitivity","central","varied","open","held_ideal","held_2afc"):
            for label,doms in (("pooled",("nominal","shift")),("nominal",("nominal",)),("shift",("shift",))):
                d = [per[dom,arm,metric]-per[dom,ref,metric] for dom in doms]
                mean,lo,hi = interval(d,rng)
                paired.append(dict(contrast=name,arm=arm,reference=ref,metric=metric,domain=label,
                                   delta=mean,lo=lo,hi=hi))
    save(OUT/"summary.csv",summary)
    save(OUT/"paired.csv",paired)
    for r in paired:
        if r["domain"]=="pooled" and r["metric"] in ("held","sensitivity","held_ideal"):
            print(r["contrast"],r["metric"],round(r["delta"],4),[round(r["lo"],4),round(r["hi"],4)])


if __name__=="__main__":
    lock() if sys.argv[1]=="--lock" else main(sys.argv[1])
