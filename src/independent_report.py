"""Audit the independent outputs and plot paired differences without refitting."""
import csv
import numpy as np
from src.independent_prepare import SPLIT, OUT, locked
from src.independent_eval import TIE


def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def verify():
    _,cuts,keys = locked()
    rows = read("per_seed.csv")
    assert len(rows)==55
    with np.load(OUT/"predictions.npz") as z:
        np.testing.assert_array_equal(z["keys"],keys)
        y = z["truth"]
        assert y.reshape(40,16).sum(1).tolist()==[8]*40
        for row in rows:
            prefix = row["seed"]+"_"+row["arm"]
            name = row["method"]
            p,c,m,d,score = z[prefix+"_"+name]
            call = score>=cuts[prefix][name]
            np.testing.assert_array_equal(c,call)
            priority = np.where(call,1-p,5*p)
            ids = sorted(range(640),key=lambda i:(-m[i],-priority[i],TIE[i]))
            np.testing.assert_array_equal(np.flatnonzero(d),sorted(ids[:64]))
            for mask,tag in [(m,""),(d,"auto_")]:
                included = mask==0
                for field, flags in [("misses",y & ~call),("alarms",~y & call),
                                     ("correct_releases",~y & ~call)]:
                    assert int(row[tag+field])==np.count_nonzero(included & flags)
    print("Verified",len(rows),"rows and review queues")


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = read("paired.csv")
    fig,ax = plt.subplots(figsize=(9,4.4),layout="constrained")
    ax.axvline(0,color="#64748b",ls="--",lw=1)
    labels = []
    for j,r in enumerate(data):
        x,lo,hi = (float(r[k]) for k in ("delta","low","high"))
        labels.append(("All views" if r["arm"]=="all" else "Withheld views")+
                      ("   /   misses" if r["metric"]=="auto_misses" else "   /   false alarms"))
        color = "#036b75" if j<2 else "#765493"
        ax.plot([lo,hi],[j,j],lw=3,color=color)
        ax.scatter(x,j,s=58,color=color,zorder=3)
        ax.text(x,j-.16,f"{x:+.1f}   [{lo:+.1f}, {hi:+.1f}]",ha="center",color=color,fontsize=10)
    ax.set_yticks(range(4),labels)
    ax.set_ylim(3.55,-.75)
    ax.margins(x=.22)
    ax.set_xlabel("Fusion minus image-only errors per 640 inspections (negative favors fusion)")
    ax.set_title(f"Synthetic {SPLIT}   /   64 reviews",loc="left",weight="bold",pad=15)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
    fig.text(.99,.98,"Paired 95% bootstrap intervals",ha="right",va="top",fontsize=9)
    fig.savefig(OUT/"comparison.png",dpi=130)
    plt.close(fig)


if __name__=="__main__":
    verify()
    plot()
