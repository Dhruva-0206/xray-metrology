"""Train a small canonical-patch connectivity classifier and compare it on development data.

python -m src.connect_train pilot   (development only; descriptive thresholds)
"""
import sys
import numpy as np

from src.connect_bank import OUT

POS = np.array([False,True,False,False,True])   # open, bridge, cut, flank, shaved
NECK = "2a7428786ee80b1bec719512eaab85927fbaf452663dbcea3fafa7d2c34e92ee"
CHANNELS = {"both":[0,1],"fbp":[0],"cnn":[1]}


def load(name):
    with np.load(OUT/f"{name}.npz") as z:
        return {k:z[k] for k in z.files}


def inputs(patches,channels):
    """patches (..., 2 fluxes axis handled by caller) -> (N, C+1, V, U) with a flux channel."""
    p = patches[:,:,:,channels]                      # scene, flux, variant, channel, V, U
    s,f,k = p.shape[:3]
    flux = np.broadcast_to(np.array([-1.,1.],dtype="f")[None,:,None,None,None,None],(s,f,k,1)+p.shape[-2:])
    return np.concatenate([p,flux],axis=3).reshape(s*f*k,len(channels)+1,*p.shape[-2:])


def network(c):
    import torch.nn as nn
    def block(i,o,s):
        return nn.Sequential(nn.Conv2d(i,o,3,stride=s,padding=1),nn.BatchNorm2d(o),nn.ReLU())
    return nn.Sequential(block(c,24,1),block(24,32,2),block(32,48,2),block(48,64,2),
                         nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.2),nn.Linear(64,1))


def fit(x,y,seed=0,epochs=14):
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = network(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(),lr=2e-3,weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,total_steps=epochs*int(np.ceil(len(x)/128)))
    w = np.where(y,.5/y.mean(),.5/(1-y.mean())).astype("f")
    X,Y,W = map(torch.from_numpy,(x,y.astype("f"),w))
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="none")
    for _ in range(epochs):
        model.train()
        for idx in np.array_split(rng.permutation(len(x)),int(np.ceil(len(x)/128))):
            b = X[idx]
            if rng.random()<.5:
                b = b.flip(-1)     # swap joints
            if rng.random()<.5:
                b = b.flip(-2)     # mirror across axis
            loss = (loss_fn(model(b)[:,0],Y[idx])*W[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    return model


def predict(model,x):
    import torch
    with torch.inference_mode():
        X = torch.from_numpy(x)
        out = [sum(model(t)[:,0] for t in (b,b.flip(-1),b.flip(-2),b.flip(-1).flip(-2)))/4
               for b in X.split(512)]
    return torch.cat(out).numpy()


def report(label,score,shape):
    s = score.reshape(shape)                          # scene, flux, variant
    t = np.sort(s[...,POS].ravel())[-int(np.ceil(.8*s[...,POS].size))]
    hit = s>=t
    rank = ((s[...,1]>s[...,2])+.5*(s[...,1]==s[...,2])).mean()
    return dict(model=label,sens=hit[...,POS].mean(),open=hit[...,0].mean(),cut=hit[...,2].mean(),
                flank=hit[...,3].mean(),rank=rank)


def pilot():
    import torch
    torch.set_num_threads(8)
    from src.neck_score import load_models, scores
    train = load("pilot_train")
    y = np.tile(POS,train["patches"].shape[0]*2)
    models,_ = load_models(NECK)
    for name in ("pilot_nominal","pilot_shift"):
        d = load(name)
        old = scores(models,d["neck"])
        for k in ("frozen","combined"):
            print(name,{a:round(float(b),3) for a,b in report(k,old[k],old[k].shape).items() if a!="model"},k)
    for label,ch in CHANNELS.items():
        model = fit(inputs(train["patches"],ch),y)
        for name in ("pilot_nominal","pilot_shift"):
            d = load(name)
            s = predict(model,inputs(d["patches"],ch))
            r = report(label,s,d["patches"].shape[:3])
            print(name,{a:round(float(b),3) for a,b in r.items() if a!="model"},label,flush=True)


if __name__=="__main__":
    pilot() if sys.argv[1]=="pilot" else None
