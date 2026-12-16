"""Plot V2 validation results after the five-seed analysis."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from src.robustness import RUNS,OUT,MODELS,SEEDS


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main():
    fig,(left,right)=plt.subplots(1,2,figsize=(11,4.9))
    fig.subplots_adjust(left=.08,right=.97,bottom=.23,top=.77,wspace=.32)
    colors=["#087f83","#bd5623","#594099","#235797"]
    for name,color in zip(MODELS,colors):
        curves=np.array([[float(row["validation_l1"]) for row in read(RUNS/str(seed)/"history.csv")
                          if row["model"]==name] for seed in SEEDS])
        left.plot(range(1,9),curves.mean(0),color=color,label=name.title(),lw=2)
        left.fill_between(range(1,9),curves.min(0),curves.max(0),color=color,alpha=.08)
    left.set(xlabel="Epoch",ylabel="Validation image L1",xticks=range(1,9))
    left.legend(frameon=False,fontsize=9)
    left.set_title("Validation loss by epoch",loc="left",pad=14)
    results=read(OUT/"summary.csv")
    labels=[]
    right.axvline(0,color="#48566a",ls="--",lw=1)
    for i,(r,color) in enumerate(zip(results[1:],["#697586",*colors])):
        labels.append(r["method"].title())
        lo,estimate,hi=[float(r[k]) for k in ("lo","delta_pp","hi")]
        right.plot([lo,hi],[i,i],color=color,lw=2)
        right.scatter(estimate,i,color=color,s=46,zorder=3)
    right.set(yticks=range(5),yticklabels=labels,ylim=(4.7,-.7),
              xlabel="Miss rate minus FBP (percentage points)")
    right.set_title("Misses at 25% false alarms",loc="left",pad=14)
    for ax in (left,right):
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",color="#dee5ed",lw=.6)
        ax.set_axisbelow(True)
    fig.text(.045,.91,"V2 simulation   /   Five training seeds, 40 validation scenes",fontsize=16,weight="bold")
    fig.text(.045,.055,"Left: mean and seed range.   Right: paired 95% bootstrap intervals for forced binary calls. Negative favors the alternative.",fontsize=9)
    fig.savefig(OUT/"replication.png",dpi=140)


if __name__=="__main__":
    main()
