"""Independent CPU replay of one scan per acquisition setting and arm."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from src.withheld import OUT, retained
from src.bridge_v2 import ROOT, VIEWS, FLUX, SCALE, THETA, radon
from src.local_edits import alternatives


def main():
    for arm in ("all","withheld"):
        images=np.load(OUT/(arm+"_images.npy"))
        scores=np.load(OUT/(arm+"_scores.npy"))
        meta=np.load(OUT/(arm+"_decisions.npz"))["metadata"]
        errors=[]
        for j,v in enumerate(VIEWS):
            for k,f in enumerate(FLUX):
                i=2*j+k
                slot=j%2
                key=int(meta[16*i,0])
                with np.load(ROOT/"validation"/f"{key:04}.npz") as z:
                    obs=z[f"counts_{v}_{f}"][slot]
                    a=alternatives(images[i,j,k,slot],z["centers_yx"])
                    blur=float(z["blur"])
                keep=~retained(obs) if arm=="withheld" else np.ones(v,bool)
                theta=THETA[::120//v][keep]
                rays=np.stack([radon(im.astype(float),theta) for im in a])
                mu=f*gaussian_filter1d(np.exp(-SCALE*rays),blur,axis=1)
                delta=(mu[1:]-mu[0]-obs[:,keep]*np.log(mu[1:]/mu[0])).sum((1,2))
                reference=scores[i,j,k,slot,3:9]
                errors.extend(abs(delta-reference)/(1+abs(delta)))
                np.testing.assert_allclose(delta,reference,rtol=.002,atol=.05)
        print(arm,"max abs difference divided by (1+abs reference)",max(errors))


if __name__=="__main__":
    main()
