"""CPU replay of all image costs and stratified calibration likelihoods."""
import json
import hashlib
import numpy as np
from scipy.ndimage import gaussian_filter1d
from src.bridge_v2 import ROOT, FLUX, VIEWS, THETA, SCALE, radon, BASE
from src.freeze import OUT as DEST, SEEDS, ARMS, LOCK
from src.fit_surfaces import templates


def main(DEST=DEST, split="calibration", keys=None):
    assert split in ("calibration","test","shift")
    assert LOCK.read_bytes()==(DEST/"lock.json").read_bytes()
    log=json.loads(LOCK.read_text())
    keys = log["calibration_keys"] if keys is None else keys
    result=[]
    for seed in SEEDS:
        folder=BASE/f"outputs/bridge_models/{seed}"
        assert log["checkpoints"][str(seed)]==hashlib.sha256((folder/"image.pt").read_bytes()).hexdigest()
        for arm in ARMS:
            images=np.load(DEST/f"{seed}_{arm}.npy",mmap_mode="r")
            cached=np.load(DEST/f"{seed}_{arm}_templates.npy",mmap_mode="r")
            cost=np.load(DEST/f"{seed}_{arm}_costs.npy").reshape(640,2,12)
            flat=images.reshape(-1,128,128)
            precise=np.vstack([np.square(cached[h:h+16].astype(float)-flat[h:h+16,None]).sum((2,3))
                               for h in range(0,640,16)])
            np.testing.assert_allclose(precise,cost[:,1],rtol=2e-6,atol=1e-7)
            print(seed,arm,"image check passed",flush=True)
            for j,v in enumerate(VIEWS):
                i=(7*seed+j)%40
                slot=(seed+j)%2
                k=(seed+j//2)%2
                f=FLUX[k]
                n=i*16+j*4+k*2+slot
                a=images[i,j,k,slot]
                edits,_=templates(a)
                np.testing.assert_array_equal(edits,cached[n])
                np.testing.assert_allclose(((edits.astype(float)-a)**2).sum((1,2)),cost[n,1],rtol=2e-6,atol=1e-7)
                with np.load(ROOT/split/f"{keys[i]:04}.npz") as z:
                    obs=z[f"counts_{v}_{f}"][slot]
                    blur=float(z["blur"])
                use=np.arange(v)%3==1 if arm=="withheld" else np.ones(v,bool)
                angles=THETA[::120//v][use]
                rays=np.stack([radon(im.astype(float),angles) for im in [a,*edits]])
                mu=f*gaussian_filter1d(np.exp(-SCALE*rays),blur,axis=1)
                delta=(mu[1:]-mu[:1]-obs[:,use]*np.log(mu[1:]/mu[:1])).sum((1,2))
                np.testing.assert_allclose(delta,cost[n,0],rtol=.002,atol=.05)
                result.append(float(np.max(abs(delta-cost[n,0])/(1+abs(delta)))))
    print("Crops",len(result),"candidate costs",12*len(result),"max scaled error",max(result))


if __name__=="__main__":
    main()
