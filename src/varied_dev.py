"""Development comparison on varied interruption shapes. Descriptive thresholds only.

python -m src.varied_dev
"""
import numpy as np

from src.connect_train import fit, inputs, network, predict
from src.sensitivity_diagnosis import save
from src.varied_bank import CUTS, HELD, OUT, POS, TRAIN

NECK = "2a7428786ee80b1bec719512eaab85927fbaf452663dbcea3fafa7d2c34e92ee"
GROUPS = {"central":[2],"varied":[5,6,7,8],"held":list(HELD),"open":[0],"flank":[3]}


def load(name):
    with np.load(OUT/f"{name}.npz") as z:
        return {k:z[k] for k in z.files}


def counts_inputs(d,variants=None):
    """Canonical projection windows -> (N, 3, views, offsets): line integral, flux, view angle."""
    w = d["windows"] if variants is None else d["windows"][:,:,variants]
    s,f,k,a,t = w.shape
    rel = np.broadcast_to((d["rel"]/90-1)[:,None,None,:,None],w.shape)
    flux = np.broadcast_to(np.array([-1.,1.],dtype="f")[None,:,None,None,None],w.shape)
    return np.stack([w/20,flux,rel],axis=3).reshape(s*f*k,3,a,t).astype("f")


def fit_counts(x,y,seed=0,epochs=14):
    """Same optimiser as the patch model, without flips that do not map views onto views."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = network(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(),lr=2e-3,weight_decay=1e-4)
    steps = int(np.ceil(len(x)/128))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,total_steps=epochs*steps)
    w = np.where(y,.5/y.mean(),.5/(1-y.mean())).astype("f")
    X,Y,W = map(torch.from_numpy,(x,y.astype("f"),w))
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="none")
    for _ in range(epochs):
        model.train()
        for idx in np.array_split(rng.permutation(len(x)),steps):
            loss = (loss_fn(model(X[idx])[:,0],Y[idx])*W[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    return model


def predict_counts(model,x):
    import torch
    with torch.inference_mode():
        return torch.cat([model(b)[:,0] for b in torch.from_numpy(x).split(512)]).numpy()


def evaluate(label,s,d,domain):
    """s: (scene, flux, variant). Threshold at 80% connected sensitivity on this set."""
    t = np.sort(s[...,POS].ravel())[-int(np.ceil(.8*s[...,POS].size))]
    hit = s>=t
    row = dict(domain=domain,method=label,sensitivity=hit[...,POS].mean())
    row.update({g:hit[...,idx].mean() for g,idx in GROUPS.items()})
    ideal = d["llr"][...,0]>d["llr"][...,1]             # scene, flux, cut
    for g in ("central","varied","held"):
        cols = [list(CUTS).index(c) for c in GROUPS[g]]
        rank = np.mean([(s[...,1]>s[...,c])+.5*(s[...,1]==s[...,c]) for c in GROUPS[g]])
        best = ideal[...,cols].mean()
        row[g+"_2afc"] = rank
        row[g+"_ideal"] = best
        row[g+"_fraction"] = (rank-.5)/(best-.5)
    return row


def main():
    import torch
    torch.set_num_threads(8)
    from src.neck_score import load_models, scores
    train = load("dev_train")
    y = np.tile(POS[TRAIN],train["patches"].shape[0]*2)
    patch_x = inputs(train["patches"][:,:,TRAIN],[0,1])
    count_x = counts_inputs(train,TRAIN)
    del train
    patch_m = fit(patch_x,y,seed=0)
    count_m = fit_counts(count_x,y,seed=0)
    torch.save(patch_m.state_dict(),OUT/"dev_patch.pt")
    torch.save(count_m.state_dict(),OUT/"dev_counts.pt")
    del patch_x,count_x
    models,_ = load_models(NECK)
    rows = []
    for domain in ("nominal","shift"):
        d = load("dev_"+domain)
        shape = d["patches"].shape[:3]
        p = predict(patch_m,inputs(d["patches"],[0,1])).reshape(shape)
        c = predict_counts(count_m,counts_inputs(d)).reshape(shape)
        z = lambda a:(a-a.mean())/a.std()
        old = scores(models,d["neck"])
        for label,s in (("patch",p),("counts",c),("fusion",z(p)+z(c)),
                        ("combined",old["combined"]),("v3",old["frozen"])):
            rows.append(evaluate(label,s,d,domain))
            r = rows[-1]
            print(domain,label,*(f"{k}={r[k]:.3f}" for k in ("sensitivity","central","varied","held","open",
                                                               "held_2afc","held_ideal","held_fraction",
                                                               "central_fraction")),flush=True)
    save(OUT/"dev.csv",rows)


def robust():
    """Patch model trained on the domain-randomised bank, scored on every development set."""
    import sys
    import torch
    torch.set_num_threads(8)
    from src.neck_score import load_models, scores
    train = load("dev_mixed")
    y = np.tile(POS[TRAIN],train["patches"].shape[0]*2)
    x = inputs(train["patches"][:,:,TRAIN],[0,1])
    del train
    model = fit(x,y,seed=0)
    del x
    torch.save(model.state_dict(),OUT/"dev_robust.pt")
    models,_ = load_models(NECK)
    rows = []
    for name in ("dev_nominal","dev_shift","dev_ray","dev_fan","dev_physics","dev_locate"):
        d = load(name)
        s = predict(model,inputs(d["patches"],[0,1])).reshape(d["patches"].shape[:3])
        rows.append(evaluate("robust",s,d,name))
        r = rows[-1]
        print(name,"robust",*(f"{k}={r[k]:.3f}" for k in ("central","varied","held","open","flank",
                                                           "held_2afc","held_ideal")),flush=True)
    save(OUT/"dev_robust.csv",rows)


def stress():
    """Score saved development models on stress sets. Descriptive, development keys only."""
    import sys
    import torch
    torch.set_num_threads(8)
    from src.neck_score import load_models, scores
    patch_m,count_m = network(3),network(3)
    patch_m.load_state_dict(torch.load(OUT/"dev_patch.pt"))
    count_m.load_state_dict(torch.load(OUT/"dev_counts.pt"))
    patch_m.eval()
    count_m.eval()
    models,_ = load_models(NECK)
    rows = []
    for name in sys.argv[2:]:
        d = load(name)
        shape = d["patches"].shape[:3]
        old = scores(models,d["neck"])
        for label,s in (("patch",predict(patch_m,inputs(d["patches"],[0,1])).reshape(shape)),
                        ("counts",predict_counts(count_m,counts_inputs(d)).reshape(shape)),
                        ("combined",old["combined"]),("v3",old["frozen"])):
            rows.append(evaluate(label,s,d,name))
            r = rows[-1]
            print(name,label,*(f"{k}={r[k]:.3f}" for k in ("central","varied","held","open","flank",
                                                             "held_2afc","held_ideal")),flush=True)
    save(OUT/"dev_stress.csv",rows)


if __name__=="__main__":
    import sys
    {"stress":stress,"robust":robust}.get(sys.argv[1] if len(sys.argv)>1 else "",main)()
