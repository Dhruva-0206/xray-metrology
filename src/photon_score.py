"""Paired whole-scene cost contrasts with no holdout-dependent decisions."""
import numpy as np
from src.photon_bank import OUT, ARMS, N, GROUPS, validate
from src.sensitivity_diagnosis import save


def costs(y,calls):
    miss = y[...,None]&~calls
    alarm = ~y[...,None]&calls
    return miss,alarm,5*miss+alarm


def main():
    summary,paired,all_loss = [],[],[]
    for group,first in GROUPS.items():
        with np.load(OUT/f"{group}.npz") as z:
            validate(z["paths"])
            np.testing.assert_array_equal(z["keys"],np.arange(first,first+N))
            np.testing.assert_array_equal(z["arms"],ARMS)
            y,calls = z["y"].astype(bool),z["calls"]
            flux = z["features"][...,3]
        np.testing.assert_array_equal(y.sum(1),np.full(N,2))
        np.testing.assert_array_equal(y[:,:2],y[:,2:])
        exp = np.array([15,15,25,25,25,25,25])
        budget = flux*exp
        target = np.array([2000,2000,20000,20000])[:,None]*np.array([15,25,25,25,25,25,25])
        np.testing.assert_allclose(budget,np.broadcast_to(target,budget.shape),rtol=1e-12)
        miss,alarm,loss = costs(y,calls)
        all_loss.append(loss.mean(1))
        for i,arm in enumerate(ARMS):
            for label,sl in (("all",slice(None)),("2000",slice(0,2)),("20000",slice(2,4))):
                summary.append(dict(domain=group,arm=arm,flux=label,cases=y[:,sl].size,
                                    misses=miss[:,sl,i].sum(),alarms=alarm[:,sl,i].sum(),
                                    loss=loss[:,sl,i].mean()))
    rng = np.random.default_rng(111903)
    weights = rng.multinomial(N,np.ones(N)/N,size=(2,5000)).astype(float)
    all_loss = np.array(all_loss)
    for group,sl in (("nominal",slice(0,1)),("shift",slice(1,2)),("pooled",slice(None))):
        for i,arm in enumerate(ARMS):
            if arm=="adaptive":
                continue
            d = all_loss[sl,:,ARMS.index("adaptive")]-all_loss[sl,:,i]
            lo,hi = np.percentile(np.einsum("drs,ds->r",weights[sl],d)/d.size,[2.5,97.5])
            paired.append(dict(domain=group,control=arm,delta=d.mean(),lo=lo,hi=hi))
    save(OUT/"summary.csv",summary)
    save(OUT/"paired.csv",paired)


if __name__=="__main__":
    main()
