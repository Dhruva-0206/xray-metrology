"""Draw development comparisons from aggregate results only."""
import csv
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".cache/mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


def main():
    with (ROOT/"docs/results/neck-summary.csv").open(newline="") as f:
        table = {(r["mode"],r["method"]):r for r in csv.DictReader(f) if r["group"]=="pooled"}
    fig,(a,b) = plt.subplots(1,2,figsize=(12,4.8))
    fig.subplots_adjust(left=.14,right=.965,bottom=.21,top=.77,wspace=.6)
    navy,teal = "#122D48","#00796B"
    methods = ["frozen","base","topology","hard","combined"]
    y = np.arange(5)[::-1]
    rates = [float(table["roc",m]["cut"]) for m in methods]
    a.barh(y,rates,color=[navy,"#7991A4","#7991A4","#7991A4",teal],height=.57)
    for v,j in zip(rates,y):
        a.text(v+.01,j,f"{v:.2%}",va="center",color=navy)
    a.set(yticks=y,yticklabels=["Prior detector","Refit baseline","New features","Hard negatives","Combined"],
          xlim=(0,.85),xlabel="Disconnected cuts called bridges")
    a.set_title("At 80% observed sensitivity",weight="bold",loc="left",pad=17)
    for name,color,label in (("frozen",navy,"Prior, recalibrated"),("combined",teal,"Combined")):
        vals = [float(table["locked",name][k]) for k in ("sensitivity","cut","open","flank")]
        b.scatter(vals,np.arange(4)[::-1],s=80,label=label,color=color)
        for i,v in enumerate(vals):
            b.text(v,3-i+(.19 if name=="frozen" else -.28),f"{v:.2%}",ha="center",color=color)
    b.set(yticks=[3,2,1,0],yticklabels=["Sensitivity","Cut alarms","Open alarms","Flank alarms"],
          xlim=(-.04,1),ylim=(-.55,3.55),xlabel="Positive calls")
    b.set_title("At locked thresholds",weight="bold",loc="left",pad=17)
    b.legend(loc="lower right",frameon=False)
    for ax in (a,b):
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle("Central-cut development study   /   320 evaluation geometries",fontsize=16,color=navy)
    fig.text(.14,.04,"Left uses evaluation labels for a diagnostic comparison. Right uses calibration cutoffs only.",color=navy)
    fig.savefig(ROOT/"docs/figures/neck.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    main()
