"""Same 15 rays per angular bank for every method. No simulator labels here."""
import json
import hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from src.interpret_bank import OUT, N, FIRST, VISIBLE, THETA
from src.fit_surfaces import templates, support
from src.shape_mix import forward, nll
from src.localization_study import outside

ARMS = ("nominal","outer_plus","blur_swap")


def correction(mu,counts):
    # Estimate shared multiplicative count bias using side detectors only.
    d = abs(np.arange(128)-63.5)
    side = (d>=16)&(d<28)
    ratio = counts[side].sum(0)/np.maximum(mu[:,side].mean(0).sum(0),1.)
    ratio = np.clip(ratio,.75,1.25)
    return mu*ratio[None,None,:],ratio


def image_features(images):
    pars,preferences = [],[]
    for i,image in enumerate(images):
        lib,p = templates(image)
        cost = np.square(lib-image).sum((1,2)).reshape(3,4)
        preferences.append(float(cost[:,0].min()-cost[:,1:].min()))
        pars.append(p)
        if i==0:
            primary = lib
    p = np.stack(pars)
    center = p[:,:2]+p[:,4,None]*p[:,2:4]
    return primary,dict(image=preferences[0],ensemble_mean=np.mean(preferences),
                        image_sd=np.std(preferences),center_sd=np.linalg.norm(center.std(0)),
                        gap=p[0,5],gap_sd=p[:,5].std(),weak=p[:,-1].mean(),
                        patch_sd=images[:,55:73,55:73].std(0).mean())


def features(images,counts,blur,flux,stress):
    lib,info = image_features(images)
    for arm in ARMS if stress else ARMS[:1]:
        altered = lib.copy()
        if arm=="outer_plus":
            altered[:,outside()] *= 1.1
        assumed = 1.30-blur if arm=="blur_swap" else blur
        mu = forward(altered,assumed,flux,THETA[VISIBLE])
        adjusted,ratio = correction(mu,counts)
        raw = float(support(nll(mu,counts)))
        corrected = float(support(nll(adjusted,counts)))
        per = (adjusted-adjusted[:1]-counts*np.log(adjusted/adjusted[:1])).sum(1)
        votes = support(per.T)
        residual = (counts-mu.mean(0))/np.sqrt(mu.mean(0))
        yield dict(arm=arm,**info,mix=raw,corrected=corrected,
                   bias=np.mean(ratio-1),bias_sd=ratio.std(),view_sd=votes.std(),
                   vote_share=(votes>0).mean(),residual=np.median(abs(residual)),
                   mismatch=float(info["image"]*corrected<0),flux=flux)


def extract(job):
    n,sha = job
    path = OUT/f"{FIRST+n}.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
    result = []
    with np.load(path) as z:
        for k,(im,obs) in enumerate(zip(z["images"],z["counts"])):
            for r in features(im,obs,float(z["blur"]),(2000,20000)[k//2],n>=320):
                result.append(dict(key=FIRST+n,slot=k%2,**r))
    return result


def main():
    import csv
    records = json.loads((OUT/"manifest.json").read_text())
    assert len(records)==N
    with ProcessPoolExecutor(4) as pool,(OUT/"features.csv").open("x",newline="") as f:
        for n,rows in enumerate(pool.map(extract,enumerate(r["sha256"] for r in records))):
            if n==0:
                writer = csv.DictWriter(f,fieldnames=rows[0])
                writer.writeheader()
            writer.writerows(rows)
            if n%40==39:
                print(n+1,flush=True)


if __name__=="__main__":
    main()
