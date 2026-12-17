"""Draw aggregate V3 results without loading the test cases."""
import csv
import os

from src.final_v3_bank import BASE, OUT

os.environ["MPLCONFIGDIR"] = str(BASE/".cache/mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    with (OUT/"intervals.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (OUT/"paired.csv").open() as f:
        paired = list(csv.DictReader(f))
    fig,(left,right) = plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
    colors = ["#126289","#bf5423"]
    for group,color in zip(("nominal","shift"),colors):
        values = [r for r in rows if r["group"]==group and r["policy"]=="initial_15"
                  and r["metric"].startswith("sensitivity_")]
        x = [float(r["metric"].split("_")[1][:-2]) for r in values]
        def points(k):
            return [100*float(r[k]) for r in values]
        left.plot(x,points("mean"),"o-",color=color,label=group.title())
        left.fill_between(x,points("lo"),points("hi"),color=color,alpha=.12)
    left.set(xticks=x,ylim=(0,104),xlabel="Simulated bridge width (px)",
             ylabel="Sensitivity (%)",title="15-view detector by bridge width")
    left.legend(frameon=False,loc="lower right")
    right.axvline(0,color="#8a9197",ls="--")
    for i,group in enumerate(("nominal","shift","pooled")):
        row = next(r for r in paired if r["group"]==group and r["metric"]=="cost"
                   and r["control"]=="adaptive_stop95")
        color = (colors+["#242f40"])[i]
        right.hlines(2-i,float(row["lo"]),float(row["hi"]),color=color,lw=3)
        right.plot(float(row["mean"]),2-i,"o",color=color,ms=8)
    right.set(yticks=[0,1,2],yticklabels=["Pooled","Shift","Nominal"],ylim=(-.55,2.55),
              title="Cost difference per case",xlabel="15 views minus adaptive 95% (alarm units)")
    for ax in (left,right):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
    fig.suptitle("V3 synthetic holdout  /  95% scene-bootstrap intervals",fontsize=14)
    fig.savefig(OUT/"results.png",dpi=140)


if __name__=="__main__":
    main()
