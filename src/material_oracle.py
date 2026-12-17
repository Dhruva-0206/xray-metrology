"""Post hoc ideal-observer bound and representative controls figure."""
import csv
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter1d

from src.material_bank import (BASE, OUT, GROUPS, N, NAMES, ANGLES, SCALE,
                               controls, geometry, radon)
from src.sensitivity_diagnosis import save


def bound(mu,nu):
    """Upper bound on equal-prior error for two known product Poisson laws."""
    return .5*np.exp(-.5*np.square(np.sqrt(mu)-np.sqrt(nu)).sum())


def expected(g,images):
    # Match the simulator's float32 mean formation before casting for the bound.
    return np.stack([gaussian_filter1d(np.exp(-SCALE*radon(a,ANGLES)),g["blur"],axis=0)
                     for a in images])


def examine(job):
    group,n = job
    g = geometry(group,n,GROUPS[group]+n)
    im = controls(g)[0]
    mu = expected(g,im[[1,2]])
    return [bound(*(mu*f).astype(float)) for f in (2000,20000)]


def figure():
    os.environ["MPLCONFIGDIR"] = str(BASE/".cache/mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # First nominal 3 px neck in the widest gap stratum. No outcome selection.
    g = geometry("nominal",33,GROUPS["nominal"]+33)
    images = controls(g)[0]
    with (OUT/"rates.csv").open() as f:
        rates = {r["variant"]:r for r in csv.DictReader(f) if r["group"]=="pooled"}
    fig,axes = plt.subplots(2,5,figsize=(12,5),height_ratios=[1,.8],layout="constrained")
    for j,(name,title) in enumerate(zip(NAMES,("Open","Bridge","Central cut","Flank deposit","Shaved bridge"))):
        ax = axes[0,j]
        ax.imshow(images[j,45:83,45:83],cmap="gray",vmin=0,vmax=1,interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
        ax = axes[1,j]
        r = rates[name]
        m,lo,hi = [100*float(r[k]) for k in ("mean","lo","hi")]
        ax.bar([0],[m],color="#236293" if j in (1,4) else "#ba512d",width=.7)
        ax.errorbar(0,m,yerr=[[m-lo],[hi-m]],color="black",capsize=4)
        ax.text(0,hi+4,f"{m:.1f}%",ha="center")
        ax.set(ylim=(0,100),xlim=(-1,1),xticks=[],yticks=[0,50,100])
        if j:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Positive calls (%)")
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle("Frozen detector  /  simulated inputs and pooled bridge calls",fontsize=15)
    fig.supxlabel("Blue = connected     •     Orange = disconnected     •     95% scene-bootstrap intervals",fontsize=10)
    fig.savefig(OUT/"controls.png",dpi=140)
    plt.close(fig)


def main():
    rows = []
    with ProcessPoolExecutor(4) as pool:
        for group,first in GROUPS.items():
            with np.load(OUT/f"{group}_decisions.npz") as z:
                calls = z["call"]
            bounds = list(pool.map(examine,[(group,n) for n in range(N)]))
            for n,values in enumerate(bounds):
                for k,value in enumerate(values):
                    rows.append(dict(group=group,key=first+n,flux=(2000,20000)[k],
                                     upper=value,cut_alarm=int(calls[n,k,2]),
                                     bridge_miss=int(not calls[n,k,1])))
    save(OUT/"oracle.csv",rows)
    for threshold in (.05,.01):
        subset = [r for r in rows if r["upper"]<=threshold]
        print(threshold,len(subset),sum(r["cut_alarm"] for r in subset),
              sum(r["bridge_miss"] for r in subset))
    figure()


if __name__=="__main__":
    main()
