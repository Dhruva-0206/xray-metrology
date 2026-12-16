"""V2 development figures with identical intensity ranges for paired examples."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.detectability import OUT,ROOT,METHODS

def main():
    with (OUT/"summary.csv").open() as f:
        data=[r for r in csv.DictReader(f) if r["split"]=="validation" and r["adj"]=="4"]
    fig,axes=plt.subplots(2,3,figsize=(11,7))
    for ax,m,name in zip(axes.flat,METHODS,["FBP","Gaussian","CNN 1 · Image","CNN 2 · Boundary","CNN 3 · Projection","CNN 4 · Combined"]):
        cells={r["value"]:r for r in data if r["method"]==m and r["field"]=="width_views"}
        widths=[.5,1.,2.,3.,5.]
        views=[15,30,60,120]
        counts=np.zeros((5,4))
        for i,w in enumerate(widths):
            for j,v in enumerate(views):
                r=cells[f"{w}/{v}"]
                assert int(r["bridges"])==16
                counts[i,j]=16-int(r["miss"])-int(r["review"])
                ax.text(j,i,int(counts[i,j]),ha="center",va="center",
                        color="white" if counts[i,j]<10 else "black",weight="bold")
        ax.imshow(counts,cmap="viridis",vmin=0,vmax=16,aspect="auto")
        ax.set_xticks(range(4),views)
        ax.set_yticks(range(5),widths)
        ax.set_title(name,loc="left")
    fig.suptitle("Simulated bridges detected out of 16 scans per cell",fontsize=16)
    fig.supxlabel("Projection count    ·    8 scenes × 2 exposures per cell    ·    4-neighbor rule",fontsize=11)
    fig.supylabel("Bridge thickness (pixels)")
    fig.tight_layout()
    fig.savefig(OUT/"detectability.png",dpi=145)
    plt.close(fig)
    with (OUT/"validation_calls.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if r["adj"]=="4" and r["clean"]==r["truth"]==r["fbp"]]
    fig,axes=plt.subplots(2,3,figsize=(9,6))
    for i,(method,t) in enumerate([("combined","1"),("projection","0")]):
        candidates=[r for r in rows if r["method"]==method and r["truth"]==t and r["pred"]==str(1-int(t))]
        print(method,len(candidates),len(set(r["key"] for r in candidates)))
        r=candidates[0]
        key,slot=int(r["key"]),int(r["slot"])
        with np.load(ROOT/"validation"/f"{key:04}.npz") as z:
            clean=z["clean"][slot]
            fbp=z["fbp_"+r["views"]+"_"+r["flux"]][slot]
            h=list(z["views"]).index(int(r["views"]))*2+list(z["flux"]).index(int(r["flux"]))
        pred=np.load(OUT/"validation"/f"{key:04}.npy")[METHODS.index(method)-2,h,slot]
        for ax,im,title in zip(axes[i],[clean,fbp,pred],["Clean target","FBP","CNN 4" if i==0 else "CNN 3"]):
            ax.imshow(im[44:84,44:84],cmap="gray",vmin=0,vmax=1,interpolation="nearest")
            ax.contour(im[44:84,44:84],levels=[.5],colors=["#ffba49"],linewidths=.7)
            ax.set_xticks([]);ax.set_yticks([])
            ax.set_title(title)
        axes[i,0].set_ylabel(("Bridge lost" if i==0 else "Apparent bridge")+f" · scene {key}")
        axes[i,1].set_xlabel(f"{r['views']} views, {r['flux']} photons per bin")
    fig.suptitle("Validation examples   /   gold contours at intensity 0.5")
    fig.tight_layout()
    fig.savefig(OUT/"examples.png",dpi=125)


if __name__=="__main__":
    main()
